"""Embed saved chunk text with OpenAI or inspect an individual chunk."""

import argparse
from dataclasses import dataclass
from dataclasses import dataclass
import json
import os
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tiktoken
from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from app.chunking import ChunkRecord
from app.cli import write_json
from app.sources import SOURCE_TYPE_PDF, SUPPORTED_SOURCE_TYPES
from app.vector_store import CONTENT_TYPES, FRONT_MATTER_CONTENT_TYPES

MODEL_NAME = "text-embedding-3-small"
EXPECTED_EMBEDDING_DIMENSION = 1536
MAX_INPUT_TOKENS = 8192
MAX_REQUEST_TOKENS = 300_000
MAX_BATCH_SIZE = 2048
MATRIX_NAME = "embeddings.npy"
MANIFEST_NAME = "embeddings_manifest.json"
TEXT_FIELD_AUTO = "auto"
TEXT_FIELD_ORIGINAL = "text"
TEXT_FIELD_EMBEDDING = "embedding_text"


@dataclass(frozen=True)
class EmbeddingRunSummary:
    """Observability metrics for an embedding generation or cache-reuse run."""

    generated_count: int
    reused_count: int
    embedding_dimension: int
    api_tokens_used: int
    estimated_tokens: int


def load_chunks(path: Path) -> tuple[list[ChunkRecord], str]:
    raw = path.read_bytes()
    chunks = json.loads(raw)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Expected a nonempty JSON array of chunk records")

    seen_ids: set[str] = set()
    for row, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk record {row} must be a JSON object")
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")
        source_type = chunk.get("source_type")
        page = chunk.get("page_number")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"Chunk record {row} requires a nonblank chunk_id")
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID {chunk_id!r}")
        seen_ids.add(chunk_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk {chunk_id!r} requires nonblank text")
        if source_type is None or source_type == SOURCE_TYPE_PDF:
            if type(page) is not int or page < 1:
                raise ValueError(f"Chunk {chunk_id!r} requires a positive integer page number")
        elif source_type in SUPPORTED_SOURCE_TYPES:
            locations = chunk.get("locations")
            if not isinstance(locations, list) or not locations or not all(
                isinstance(loc, dict) for loc in locations
            ):
                raise ValueError(
                    f"Chunk {chunk_id!r} ({source_type}) requires a nonempty locations list"
                )
        else:
            raise ValueError(f"Chunk {chunk_id!r} has unsupported source_type {source_type!r}")
    return chunks, sha256(raw).hexdigest()


def count_tokens(inputs: list[tuple[str, str]]) -> list[int]:
    encoding = tiktoken.encoding_for_model(MODEL_NAME)
    counts = []
    for label, text in inputs:
        # Count literal text, including strings that resemble special tokens.
        count = len(encoding.encode_ordinary(text))
        if not 1 <= count <= MAX_INPUT_TOKENS:
            raise ValueError(
                f"{label} has {count:,} tokens. The model accepts 1–{MAX_INPUT_TOKENS:,} tokens per input."
            )
        counts.append(count)
    return counts


def batch_ranges(counts: list[int], batch_size: int) -> Iterator[tuple[int, int]]:
    start = 0
    tokens = 0
    for index, count in enumerate(counts):
        if index - start == batch_size or tokens + count > MAX_REQUEST_TOKENS:
            yield start, index
            start = index
            tokens = 0
        tokens += count
    yield start, len(counts)


def validate_matrix(matrix: np.ndarray, rows: int, dimension: int) -> None:
    if matrix.shape != (rows, dimension) or dimension < 1:
        raise ValueError(f"Expected an embedding matrix with shape ({rows}, {dimension}), got {matrix.shape}")
    if not np.issubdtype(matrix.dtype, np.floating) or not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix must contain only finite floating-point values")


def request_embeddings_with_usage(client: OpenAI, texts: list[str]) -> tuple[np.ndarray, int]:
    """Request embeddings from OpenAI and return ``(float32_matrix, api_tokens_used)``."""
    response = client.embeddings.create(model=MODEL_NAME, input=texts, encoding_format="float")
    rows = [None] * len(texts)
    for item in response.data:
        index = item.index
        if type(index) is not int or not 0 <= index < len(rows) or rows[index] is not None:
            raise ValueError("OpenAI returned an invalid or duplicate embedding index")
        rows[index] = item.embedding
    if any(row is None for row in rows):
        raise ValueError("OpenAI response is missing one or more embedding indexes")
    try:
        matrix = np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("OpenAI returned inconsistent or invalid embedding vectors") from exc
    dimension = matrix.shape[1] if matrix.ndim == 2 else 0
    validate_matrix(matrix, len(texts), dimension)

    usage = getattr(response, "usage", None)
    raw_tokens = getattr(usage, "total_tokens", None)
    if raw_tokens is None:
        raw_tokens = getattr(usage, "prompt_tokens", None)
    tokens_used = int(raw_tokens) if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) else 0
    return matrix, tokens_used


def request_embeddings(client: OpenAI, texts: list[str]) -> np.ndarray:
    """Request embeddings from OpenAI and return the validated float32 matrix."""
    matrix, _ = request_embeddings_with_usage(client, texts)
    return matrix


def api_client() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the environment before requesting embeddings")
    return OpenAI(max_retries=2, timeout=30.0)


def format_openai_error(exc: APIError) -> str:
    """Return a safe diagnostic message without echoing provider error bodies."""
    if isinstance(exc, APIStatusError):
        if exc.status_code in (401, 403):
            detail = "Check OPENAI_API_KEY and the project's permissions."
        elif exc.status_code == 429:
            detail = "Check the project's rate limits and available API quota."
        else:
            detail = "Check the request or try again later."
        return f"OpenAI embedding request failed (HTTP {exc.status_code}). {detail}"
    if isinstance(exc, APIConnectionError):
        return "Could not reach OpenAI or the request timed out after retries."
    return "OpenAI could not complete the embedding request."


def validate_contextualized_chunks(chunks: Sequence[ChunkRecord]) -> None:
    """Reject incomplete V3 contextualization before embedding or full indexing.

    Rules:
    - Front matter chunks (``cover``, ``dedication``, ``table_of_contents``) skip
      LLM summary generation and must use original ``text`` as ``embedding_text``.
    - All other chunks (``body``, ``heading``, ``exercise``, or untyped V3 chunks)
      must carry both a nonblank ``contextual_summary`` and a nonblank
      ``embedding_text`` that preserves the original chunk ``text`` verbatim.
    """
    invalid: list[str] = []
    skipped_types = set(FRONT_MATTER_CONTENT_TYPES)
    valid_types = set(CONTENT_TYPES)

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        original_text = chunk["text"]
        content_type = chunk.get("content_type")
        summary = chunk.get("contextual_summary")
        embedding_text = chunk.get("embedding_text")

        if content_type is not None and (
            not isinstance(content_type, str) or content_type not in valid_types
        ):
            invalid.append(chunk_id)
            continue

        if content_type in skipped_types:
            # Front matter intentionally skips summary generation; embedding_text == original text.
            if (
                (summary is not None and not isinstance(summary, str))
                or not isinstance(embedding_text, str)
                or embedding_text != original_text
            ):
                invalid.append(chunk_id)
            continue

        if (
            not isinstance(summary, str)
            or not summary.strip()
            or not isinstance(embedding_text, str)
            or not embedding_text.strip()
            or original_text not in embedding_text
        ):
            invalid.append(chunk_id)

    if invalid:
        sample = ", ".join(repr(cid) for cid in invalid[:3])
        raise ValueError(
            f"Incomplete contextualization: {len(invalid)} of {len(chunks)} chunk(s) "
            f"are missing valid contextual_summary/embedding_text (e.g., {sample}). "
            "Complete contextual summary generation before embedding or indexing V3."
        )


def resolve_text_field(
    chunks: Sequence[ChunkRecord],
    text_field: str = TEXT_FIELD_AUTO,
) -> str:
    """Resolve which text field to embed (``text`` for V1/V2, ``embedding_text`` for V3).

    In ``auto`` mode, any chunk containing ``contextual_summary``, ``embedding_text``,
    or ``content_type`` activates V3 validation across the entire file so partially
    contextualized inputs are rejected rather than silently embedded with raw text.
    """
    if text_field == TEXT_FIELD_ORIGINAL:
        return TEXT_FIELD_ORIGINAL
    if text_field == TEXT_FIELD_EMBEDDING:
        validate_contextualized_chunks(chunks)
        return TEXT_FIELD_EMBEDDING
    if text_field == TEXT_FIELD_AUTO:
        has_contextual_fields = any(
            "contextual_summary" in chunk
            or "embedding_text" in chunk
            or "content_type" in chunk
            for chunk in chunks
        )
        if has_contextual_fields:
            validate_contextualized_chunks(chunks)
            return TEXT_FIELD_EMBEDDING
        return TEXT_FIELD_ORIGINAL
    raise ValueError(f"Unsupported text_field {text_field!r}")


def get_chunk_embedding_text(
    chunk: ChunkRecord,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> str:
    """Extract the embedding input string from a chunk according to ``text_field``."""
    if text_field == TEXT_FIELD_EMBEDDING:
        value = chunk.get("embedding_text")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Chunk {chunk['chunk_id']!r} requires nonblank embedding_text")
        return value
    return chunk["text"]


def embed_batches_with_usage(
    chunks: Sequence[ChunkRecord],
    batches: Sequence[tuple[int, int]],
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> tuple[np.ndarray, int]:
    """Request embeddings for precomputed batch ranges and report total API tokens."""
    if not chunks:
        raise ValueError("Cannot embed an empty list of chunks")
    matrix = None
    total_tokens = 0
    with api_client() as client:
        for start, end in batches:
            batch_texts = [get_chunk_embedding_text(chunk, text_field) for chunk in chunks[start:end]]
            batch, batch_tokens = request_embeddings_with_usage(client, batch_texts)
            total_tokens += batch_tokens
            if matrix is None:
                matrix = np.empty((len(chunks), batch.shape[1]), dtype=batch.dtype)
            validate_matrix(batch, end - start, matrix.shape[1])
            matrix[start:end] = batch
    if matrix is None:
        raise ValueError("No embedding batches were produced")
    validate_matrix(matrix, len(chunks), matrix.shape[1])
    return matrix, total_tokens


def embed_batches(
    chunks: Sequence[ChunkRecord],
    batches: Sequence[tuple[int, int]],
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> np.ndarray:
    """Request embeddings from OpenAI for precomputed batch index ranges."""
    matrix, _ = embed_batches_with_usage(chunks, batches, text_field=text_field)
    return matrix


def embed_chunks_with_usage(
    chunks: Sequence[ChunkRecord],
    batch_size: int = 128,
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> tuple[np.ndarray, int]:
    """Validate chunk token lengths, embed with MODEL_NAME, and return ``(matrix, tokens)``."""
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
    if not chunks:
        raise ValueError("Cannot embed an empty list of chunks")
    resolved_field = resolve_text_field(chunks, text_field)
    counts = count_tokens(
        [(f"Chunk {chunk['chunk_id']!r}", get_chunk_embedding_text(chunk, resolved_field)) for chunk in chunks]
    )
    batches = list(batch_ranges(counts, batch_size))
    return embed_batches_with_usage(chunks, batches, text_field=resolved_field)


def embed_chunks(
    chunks: Sequence[ChunkRecord],
    batch_size: int = 128,
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> np.ndarray:
    """Validate chunk token lengths and embed chunks with MODEL_NAME."""
    matrix, _ = embed_chunks_with_usage(chunks, batch_size=batch_size, text_field=text_field)
    return matrix


def embed_question(question: str) -> np.ndarray:
    """Validate and embed a single question using MODEL_NAME. Returns a 1D float32 vector."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonblank string")
    count_tokens([("Question", question)])
    with api_client() as client:
        vectors = request_embeddings(client, [question])
    return vectors[0]


def print_summary(
    matrix: np.ndarray,
    started: float,
    *,
    generated_count: int | None = None,
    reused_count: int | None = None,
    api_tokens_used: int | None = None,
) -> None:
    """Print embedding matrix diagnostics, cache-reuse counts, token usage, and timing."""
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    print(f"Chunk count: {matrix.shape[0]:,}")
    if generated_count is not None and reused_count is not None:
        print(f"Embeddings generated: {generated_count:,} | reused: {reused_count:,}")
    print(f"Embedding dimension: {matrix.shape[1]}")
    print(f"Matrix shape: {matrix.shape}")
    print(f"Matrix dtype: {matrix.dtype}")
    print(f"Vector L2 norms (min / mean / max): {norms.min():.8f} / {norms.mean():.8f} / {norms.max():.8f}")
    if api_tokens_used is not None:
        print(f"API token usage: {api_tokens_used:,}")
    print(f"Processing duration: {perf_counter() - started:.2f}s")


def try_load_cached_embeddings(
    output_dir: Path,
    chunk_ids: list[str],
    chunks_hash: str,
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> tuple[np.ndarray | None, str | None]:
    """Load and verify cached embeddings in ``output_dir`` if the output pair exists.

    Returns ``(matrix, None)`` on verified cache hit, ``(None, None)`` when no
    cached pair is present, or ``(None, reason)`` if files exist but fail integrity
    or chunk-alignment checks.
    """
    matrix_path = output_dir / MATRIX_NAME
    manifest_path = output_dir / MANIFEST_NAME
    if not (matrix_path.is_file() and manifest_path.is_file()):
        return None, None
    try:
        return load_saved(output_dir, chunk_ids, chunks_hash, text_field=text_field), None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, str(exc)


def load_saved(
    output_dir: Path,
    chunk_ids: list[str],
    chunks_hash: str,
    *,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> np.ndarray:
    with (output_dir / MANIFEST_NAME).open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a JSON object in the embedding manifest")
    if manifest.get("model") != MODEL_NAME:
        raise ValueError(
            f"Manifest model {manifest.get('model')!r} does not match expected model {MODEL_NAME!r}"
        )
    # Older V1/V2 manifests omit text_field and implicitly embedded original "text".
    manifest_text_field = manifest.get("text_field", TEXT_FIELD_ORIGINAL)
    if manifest_text_field != text_field:
        raise ValueError(
            f"Manifest text_field {manifest_text_field!r} does not match expected {text_field!r}"
        )
    if manifest.get("input_chunks_sha256") != chunks_hash:
        raise ValueError("Chunks file SHA-256 does not match the embedding manifest")
    if manifest.get("chunk_ids") != chunk_ids:
        raise ValueError("Manifest chunk IDs do not match the source chunk IDs in row order")
    dimension = manifest.get("embedding_dimension")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("Manifest embedding dimension must be a positive integer")
    with (output_dir / MATRIX_NAME).open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != manifest.get("embeddings_sha256"):
            raise ValueError("Matrix SHA-256 does not match the manifest. The output pair is incomplete or changed.")
        source.seek(0)
        matrix = np.load(source, allow_pickle=False)
    if not isinstance(matrix, np.ndarray):
        raise ValueError("Expected a NumPy array in embeddings.npy")
    validate_matrix(matrix, len(chunk_ids), dimension)
    return matrix


def check_output_paths(output_dir: Path, source: Path, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output directory is not a directory: {output_dir}")
    for name in (MATRIX_NAME, MANIFEST_NAME):
        path = output_dir / name
        if path.resolve() == source.resolve() or (path.exists() and path.samefile(source)):
            raise ValueError("Input chunks file and embedding outputs must be different files")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Output path is not a regular file: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to replace the outputs.")


def save_embeddings(
    output_dir: Path, source: Path, matrix: np.ndarray, chunk_ids: list[str],
    chunks_hash: str, overwrite: bool, *, text_field: str = TEXT_FIELD_ORIGINAL,
) -> np.ndarray:
    import fcntl

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".embeddings-", dir=output_dir) as temporary:
        staging = Path(temporary)
        matrix_path = staging / MATRIX_NAME
        np.save(matrix_path, matrix, allow_pickle=False)
        with matrix_path.open("rb") as saved:
            matrix_hash = file_digest(saved, "sha256").hexdigest()
        manifest = {
            "chunk_ids": chunk_ids,
            "model": MODEL_NAME,
            "text_field": text_field,
            "embedding_dimension": matrix.shape[1],
            "input_chunks_sha256": chunks_hash,
            "created_at": datetime.now(UTC).isoformat(),
            "locally_normalized": False,
            "embeddings_sha256": matrix_hash,
        }
        write_json(staging / MANIFEST_NAME, manifest, source=source, overwrite=False)
        # Serialize publishers and commit the checksum-bearing manifest last.
        directory_fd = os.open(output_dir, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            check_output_paths(output_dir, source, overwrite)
            with source.open("rb") as current:
                if file_digest(current, "sha256").hexdigest() != chunks_hash:
                    raise ValueError("Chunks file changed while embeddings were being generated")
            matrix_path.replace(output_dir / MATRIX_NAME)
            (staging / MANIFEST_NAME).replace(output_dir / MANIFEST_NAME)
            return load_saved(output_dir, chunk_ids, chunks_hash, text_field=text_field)
        finally:
            os.close(directory_fd)


def inspect_single(chunk: ChunkRecord, questions: list[str]) -> None:
    text = chunk["text"]
    print(f"Chunk ID: {chunk['chunk_id']}")
    if type(chunk.get("page_number")) is int:
        print(f"Page number: {chunk['page_number']}")
    elif chunk.get("citation"):
        print(f"Citation: {chunk['citation']}")
    elif chunk.get("source_type"):
        print(f"Source type: {chunk['source_type']}")
    print(f"Character count: {len(text)}")
    print(f"Chunk text:\n{text}")
    inputs = [("Chunk", text), ("Question 1", questions[0]), ("Question 2", questions[1])]
    counts = count_tokens(inputs)
    print(f"Maximum input length: {MAX_INPUT_TOKENS:,} tokens")
    for (label, _), count in zip(inputs, counts, strict=True):
        print(f"{label} tokens: {count:,}")
    with api_client() as client:
        vectors = request_embeddings(client, [text, *questions])
    chunk_vector = vectors[0]
    print(f"Embedding shape: {chunk_vector.shape}")
    print(f"Embedding dtype: {chunk_vector.dtype}")
    print(f"First 10 values: {chunk_vector[:10]}")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    print(f"L2 norm: {norms[0]:.8f}")
    if (norms == 0).any():
        raise ValueError("Cosine similarity is undefined for a zero-length vector")
    for index, question in enumerate(questions, start=1):
        similarity = np.dot(vectors[index], chunk_vector) / (norms[index] * norms[0])
        print(f"Question {index}: {question}")
        print(f"Cosine similarity: {similarity:.6f}")
    print("Cosine similarity measures vector alignment. Scores are not probabilities.")


def run(args: argparse.Namespace, started: float) -> None:
    source = args.chunks_path.expanduser()
    chunks, chunks_hash = load_chunks(source)
    resolved_text_field = resolve_text_field(chunks, getattr(args, "text_field", TEXT_FIELD_AUTO))
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    selected = None
    if args.chunk_id is not None:
        try:
            selected = chunk_ids.index(args.chunk_id)
        except ValueError:
            raise ValueError(f"No chunk with ID {args.chunk_id!r} in {source}") from None

    if args.questions:
        inspect_single(chunks[selected], args.questions)
        return

    output_dir = args.output_dir.expanduser()
    if args.inspect:
        matrix = load_saved(output_dir, chunk_ids, chunks_hash, text_field=resolved_text_field)
        print_summary(matrix, started)
        if selected is not None:
            chunk = chunks[selected]
            preview = " ".join(chunk["text"].split())[:200]
            print(f"Chunk ID: {chunk['chunk_id']}")
            if type(chunk.get("page_number")) is int:
                print(f"Page number: {chunk['page_number']}")
            elif chunk.get("citation"):
                print(f"Citation: {chunk['citation']}")
            elif chunk.get("source_type"):
                print(f"Source type: {chunk['source_type']}")
            print(f"Text preview: {preview}")
            print(f"Row index (zero-based): {selected}")
            print(f"First 10 values: {matrix[selected, :10]}")
        return

    # Reuse verified cached embeddings before token counting or API calls when
    # running normal batch embedding without --overwrite, keeping cache hits offline.
    if not args.dry_run and not args.overwrite:
        cached, mismatch = try_load_cached_embeddings(
            output_dir,
            chunk_ids,
            chunks_hash,
            text_field=resolved_text_field,
        )
        if cached is not None:
            print(f"Embedding input field: {resolved_text_field}")
            print_summary(
                cached,
                started,
                generated_count=0,
                reused_count=len(chunks),
                api_tokens_used=0,
            )
            print(
                f"Reused verified cached embeddings from {output_dir / MATRIX_NAME} "
                f"and {output_dir / MANIFEST_NAME}"
            )
            return
        if mismatch is not None:
            raise FileExistsError(
                f"Cached embeddings in {output_dir} failed verification ({mismatch}). "
                "Use --overwrite to regenerate."
            )

    counts = count_tokens(
        [
            (f"Chunk {chunk['chunk_id']!r}", get_chunk_embedding_text(chunk, resolved_text_field))
            for chunk in chunks
        ]
    )
    batches = list(batch_ranges(counts, args.batch_size))
    print(f"Embedding input field: {resolved_text_field}", flush=True)
    print(f"Chunk count: {len(chunks):,}", flush=True)
    print(f"Estimated input tokens: {sum(counts):,}", flush=True)
    print(f"Planned requests: {len(batches):,}", flush=True)
    if args.dry_run:
        print(f"Dry run complete in {perf_counter() - started:.2f}s.")
        return

    check_output_paths(output_dir, source, args.overwrite)
    matrix, api_tokens_used = embed_batches_with_usage(
        chunks,
        batches,
        text_field=resolved_text_field,
    )
    saved = save_embeddings(
        output_dir,
        source,
        matrix,
        chunk_ids,
        chunks_hash,
        args.overwrite,
        text_field=resolved_text_field,
    )
    print_summary(
        saved,
        started,
        generated_count=len(chunks),
        reused_count=0,
        api_tokens_used=api_tokens_used,
    )
    print(f"Saved and verified {output_dir / MATRIX_NAME} and {output_dir / MANIFEST_NAME}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path, help="Path to saved chunk records (JSON)")
    parser.add_argument("--output-dir", type=Path, default=Path("storage"), help="Vector directory (default: storage)")
    parser.add_argument("--batch-size", type=int, default=128, help="Maximum chunks per API request (default: 128)")
    parser.add_argument(
        "--text-field",
        choices=(TEXT_FIELD_AUTO, TEXT_FIELD_ORIGINAL, TEXT_FIELD_EMBEDDING),
        default=TEXT_FIELD_AUTO,
        help=(
            "Chunk field to embed: 'auto' (uses embedding_text for V3 contextualized chunks, "
            "text for V1/V2), 'text', or 'embedding_text' (default: auto)"
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing embedding outputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Validate inputs and estimate tokens without API calls")
    modes.add_argument("--inspect", action="store_true", help="Verify and inspect saved vectors")
    modes.add_argument("--questions", nargs=2, metavar=("FIRST", "SECOND"), help="Compare one chunk with two questions")
    parser.add_argument("--chunk-id", help="Exact chunk ID to inspect")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH_SIZE}")
    if args.questions and (not args.chunk_id or any(not question.strip() for question in args.questions)):
        parser.error("--questions requires --chunk-id and two nonblank questions")
    if args.chunk_id is not None and not (args.inspect or args.questions):
        parser.error("--chunk-id requires --inspect or --questions")
    if args.overwrite and (args.inspect or args.dry_run or args.questions):
        parser.error("--overwrite applies only to batch embedding")

    try:
        run(args, perf_counter())
    except APIError as exc:
        # Provider error bodies can echo credentials. Report safe diagnostics only.
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
