"""Index document chunks and their embeddings into local ChromaDB."""

import argparse
from dataclasses import dataclass
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
from chromadb.api.models.Collection import Collection
from openai import APIError

from app.chunking import ChunkRecord
from app.sources import (
    SOURCE_TYPE_HTML,
    SOURCE_TYPE_PDF,
    SOURCE_TYPE_SRT,
    SUPPORTED_SOURCE_TYPES,
)
from app.embeddings import (
    MANIFEST_NAME,
    MATRIX_NAME,
    MAX_BATCH_SIZE,
    MODEL_NAME,
    TEXT_FIELD_AUTO,
    TEXT_FIELD_EMBEDDING,
    TEXT_FIELD_ORIGINAL,
    embed_chunks,
    embed_chunks_with_usage,
    format_openai_error,
    load_chunks,
    load_saved,
    resolve_text_field,
    try_load_cached_embeddings,
    validate_contextualized_chunks,
    validate_matrix,
)
from app.vector_store import (
    COLLECTION_NAME,
    COLLECTION_NAME_V3,
    DEFAULT_CHROMA_DIR,
    DISTANCE_SPACE,
    PROJECT_ROOT,
    get_chroma_client,
    get_chunks_collection,
    resolve_chroma_dir,
    text_preview,
)

DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "storage" / "chunks.json"
DEFAULT_UPSERT_BATCH_SIZE = 500


@dataclass(frozen=True)
class EmbeddingLoadResult:
    """Embedding matrix alongside cache-reuse and API token observability metrics."""

    matrix: np.ndarray
    source_description: str
    generated_count: int
    reused_count: int
    api_tokens_used: int


def _compact_json(value: object) -> str:
    """Serialize structured provenance fields into compact JSON strings for ChromaDB."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def build_chunk_metadata(chunk: ChunkRecord) -> dict[str, str | int]:
    """Extract and validate Chroma-compatible metadata for PDF or multi-format chunks.

    ChromaDB metadata values must be scalar primitives (str, int, float, bool) and
    cannot be None, lists, or dicts. Structured provenance fields (``locations``,
    ``block_ids``, ``paragraph_ids``, ``source_pages``, ``paragraph_source_pages``)
    are stored as compact JSON strings so locations round-trip losslessly, while
    legacy V1/V2 PDF chunks preserve their exact minimal metadata keys.
    """
    document_name = chunk.get("document_name")
    source_type = chunk.get("source_type")
    page_number = chunk.get("page_number")
    if not isinstance(document_name, str) or not document_name.strip():
        raise ValueError(f"Chunk {chunk['chunk_id']!r} requires a nonblank document_name")

    metadata: dict[str, str | int] = {
        "document_name": document_name,
    }

    if source_type is None or source_type == SOURCE_TYPE_PDF:
        if type(page_number) is not int or page_number < 1:
            raise ValueError(f"Chunk {chunk['chunk_id']!r} requires a positive integer page_number")
        metadata["page_number"] = page_number
    elif source_type in SUPPORTED_SOURCE_TYPES:
        locations = chunk.get("locations")
        if not isinstance(locations, list) or not locations or not all(
            isinstance(loc, dict) for loc in locations
        ):
            raise ValueError(
                f"Chunk {chunk['chunk_id']!r} ({source_type}) requires a nonempty locations list"
            )
        if type(page_number) is int and page_number >= 1:
            metadata["page_number"] = page_number
    else:
        raise ValueError(f"Chunk {chunk['chunk_id']!r} has unsupported source_type {source_type!r}")

    for field in ("start_char", "end_char", "chunk_index"):
        value = chunk.get(field)
        if type(value) is int:
            metadata[field] = value

    # Preserve AA-002 shared source identity and citation metadata when present.
    for str_field in (
        "source_id",
        "source_type",
        "title",
        "canonical_url",
        "citation",
        "strategy",
        "strategy_version",
        "content_type",
        "prev_chunk_id",
        "next_chunk_id",
        "contextual_summary",
    ):
        value = chunk.get(str_field)
        if isinstance(value, str) and value.strip():
            metadata[str_field] = value

    if "split_fallback" in chunk:
        fallback = chunk.get("split_fallback")
        metadata["split_fallback"] = fallback if isinstance(fallback, str) and fallback.strip() else "none"

    block_ids = chunk.get("block_ids")
    if isinstance(block_ids, list) and all(isinstance(bid, str) for bid in block_ids):
        metadata["block_ids"] = _compact_json(block_ids)

    locations = chunk.get("locations")
    if isinstance(locations, list) and locations and all(isinstance(loc, dict) for loc in locations):
        metadata["locations"] = _compact_json(locations)
        if source_type == SOURCE_TYPE_HTML:
            sections = [
                loc["section"]
                for loc in locations
                if isinstance(loc.get("section"), str) and loc["section"].strip()
            ]
            if sections:
                metadata["section"] = sections[0]
        elif source_type == SOURCE_TYPE_SRT:
            starts = [loc["start_ms"] for loc in locations if type(loc.get("start_ms")) is int]
            ends = [loc["end_ms"] for loc in locations if type(loc.get("end_ms")) is int]
            if starts:
                metadata["start_ms"] = min(starts)
            if ends:
                metadata["end_ms"] = max(ends)
            speakers = sorted(
                {
                    loc["speaker"]
                    for loc in locations
                    if isinstance(loc.get("speaker"), str) and loc["speaker"].strip()
                }
            )
            if speakers:
                metadata["speakers"] = _compact_json(speakers)

    paragraph_ids = chunk.get("paragraph_ids")
    if isinstance(paragraph_ids, list) and all(isinstance(pid, str) for pid in paragraph_ids):
        metadata["paragraph_ids"] = _compact_json(paragraph_ids)
        metadata["paragraph_count"] = len(paragraph_ids)

    source_pages = chunk.get("source_pages")
    if isinstance(source_pages, list) and all(type(pg) is int and pg >= 1 for pg in source_pages):
        metadata["source_pages"] = _compact_json(source_pages)

    paragraph_source_pages = chunk.get("paragraph_source_pages")
    if isinstance(paragraph_source_pages, dict):
        metadata["paragraph_source_pages"] = _compact_json(paragraph_source_pages)

    return metadata


def load_or_generate_embeddings_with_stats(
    chunks: list[ChunkRecord],
    chunks_hash: str,
    embeddings_dir: Path,
    *,
    batch_size: int = 128,
    text_field: str = TEXT_FIELD_ORIGINAL,
) -> EmbeddingLoadResult:
    """Reuse verified cached embeddings when available; otherwise generate with OpenAI."""
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    cached, mismatch = try_load_cached_embeddings(
        embeddings_dir,
        chunk_ids,
        chunks_hash,
        text_field=text_field,
    )
    if cached is not None:
        return EmbeddingLoadResult(
            matrix=cached,
            source_description=f"reused verified saved embeddings from {embeddings_dir} ({MODEL_NAME})",
            generated_count=0,
            reused_count=len(chunks),
            api_tokens_used=0,
        )

    if mismatch is not None:
        print(
            f"Saved embeddings in {embeddings_dir} could not be reused ({mismatch}). "
            f"Generating fresh embeddings with {MODEL_NAME}..."
        )
    else:
        print(
            f"No saved embeddings pair found in {embeddings_dir}. "
            f"Generating embeddings with {MODEL_NAME}..."
        )

    matrix, api_tokens_used = embed_chunks_with_usage(
        chunks,
        batch_size=batch_size,
        text_field=text_field,
    )
    return EmbeddingLoadResult(
        matrix=matrix,
        source_description=f"generated with OpenAI ({MODEL_NAME})",
        generated_count=len(chunks),
        reused_count=0,
        api_tokens_used=api_tokens_used,
    )


def load_or_generate_embeddings(
    chunks: list[ChunkRecord],
    chunks_hash: str,
    embeddings_dir: Path,
    *,
    batch_size: int = 128,
) -> tuple[np.ndarray, str]:
    """Reuse verified saved embeddings when available; otherwise generate them."""
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    matrix_path = embeddings_dir / MATRIX_NAME
    manifest_path = embeddings_dir / MANIFEST_NAME

    if matrix_path.is_file() and manifest_path.is_file():
        try:
            matrix = load_saved(embeddings_dir, chunk_ids, chunks_hash)
            return matrix, f"reused verified saved embeddings from {embeddings_dir} ({MODEL_NAME})"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"Saved embeddings in {embeddings_dir} could not be reused ({exc}). "
                f"Generating fresh embeddings with {MODEL_NAME}..."
            )
    else:
        print(
            f"No saved embeddings pair found in {embeddings_dir}. "
            f"Generating embeddings with {MODEL_NAME}..."
        )

    matrix = embed_chunks(chunks, batch_size=batch_size)
    return matrix, f"generated with OpenAI ({MODEL_NAME})"


def index_chunks_with_stats(
    chunks: Sequence[ChunkRecord],
    embeddings: np.ndarray,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    require_contextual: bool = False,
    replace_existing_sources: bool = False,
) -> tuple[Collection, int, int]:
    """Upsert chunks and aligned embeddings into a named local ChromaDB collection.

    Always stores the untouched original ``chunk["text"]`` as the ChromaDB document
    (never ``embedding_text`` or ``contextual_summary``) while preserving
    ``contextual_summary`` and source/location provenance in metadata.

    When ``replace_existing_sources=True``, any previously indexed chunks belonging
    to the same ``source_id`` that are absent from ``chunks`` are deleted after the
    new chunks are upserted, leaving no stale chunks behind.
    """
    if not chunks:
        raise ValueError("Cannot index an empty sequence of chunks")
    if upsert_batch_size < 1:
        raise ValueError("upsert_batch_size must be at least 1")

    has_contextual_fields = any(
        "contextual_summary" in chunk
        or "embedding_text" in chunk
        or "content_type" in chunk
        for chunk in chunks
    )
    if require_contextual or collection_name == COLLECTION_NAME_V3 or has_contextual_fields:
        validate_contextualized_chunks(chunks)

    dimension = embeddings.shape[1] if embeddings.ndim == 2 else 0
    validate_matrix(embeddings, len(chunks), dimension)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    seen_ids: set[str] = set()
    incoming_by_source: dict[str, set[str]] = {}
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID {chunk_id!r}")
        seen_ids.add(chunk_id)
        ids.append(chunk_id)
        documents.append(chunk["text"])
        meta = build_chunk_metadata(chunk)
        metadatas.append(meta)
        source_id = meta.get("source_id")
        if isinstance(source_id, str) and source_id:
            incoming_by_source.setdefault(source_id, set()).add(chunk_id)

    client = get_chroma_client(persist_dir)
    collection = get_chunks_collection(client=client, collection_name=collection_name)
    step = min(upsert_batch_size, client.get_max_batch_size())

    for start in range(0, len(chunks), step):
        end = min(start + step, len(chunks))
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    deleted_stale_count = 0
    if replace_existing_sources and incoming_by_source:
        stale_ids: list[str] = []
        for source_id, incoming_ids in incoming_by_source.items():
            existing = collection.get(where={"source_id": source_id}, include=[])
            for existing_id in existing.get("ids") or []:
                if existing_id not in incoming_ids:
                    stale_ids.append(existing_id)
        for start in range(0, len(stale_ids), step):
            end = min(start + step, len(stale_ids))
            collection.delete(ids=stale_ids[start:end])
        deleted_stale_count = len(stale_ids)

    return collection, len(chunks), deleted_stale_count


def index_chunks(
    chunks: Sequence[ChunkRecord],
    embeddings: np.ndarray,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    require_contextual: bool = False,
    replace_existing_sources: bool = False,
) -> tuple[Collection, int]:
    """Upsert chunks and aligned embeddings into a named local ChromaDB collection."""
    collection, upserted_count, _ = index_chunks_with_stats(
        chunks,
        embeddings,
        persist_dir=persist_dir,
        collection_name=collection_name,
        upsert_batch_size=upsert_batch_size,
        require_contextual=require_contextual,
        replace_existing_sources=replace_existing_sources,
    )
    return collection, upserted_count


def print_index_summary(
    collection: Collection,
    *,
    chroma_dir: Path,
    upserted_count: int,
    sample_id: str,
    embedding_source: str,
    generated_count: int | None = None,
    reused_count: int | None = None,
    api_tokens_used: int | None = None,
    elapsed_seconds: float | None = None,
) -> None:
    """Print collection stats, embedding/token observability, and one stored record."""
    total_count = collection.count()
    sample = collection.get(
        ids=[sample_id],
        include=["documents", "metadatas", "embeddings"],
    )
    if not sample["ids"]:
        raise RuntimeError(f"Could not read back sample chunk {sample_id!r} from ChromaDB")

    stored_id = sample["ids"][0]
    stored_metadata = sample["metadatas"][0]
    stored_text = sample["documents"][0]
    stored_embedding = sample["embeddings"][0]

    print(f"ChromaDB directory: {chroma_dir}")
    print(f"Collection: {collection.name} (distance: {DISTANCE_SPACE})")
    print(f"Embeddings: {embedding_source}")
    if generated_count is not None and reused_count is not None:
        print(f"Embeddings generated: {generated_count:,} | reused: {reused_count:,}")
    print(f"Embedding dimension: {len(stored_embedding)}")
    if api_tokens_used is not None:
        print(f"API token usage: {api_tokens_used:,}")
    if elapsed_seconds is not None:
        print(f"Processing duration: {elapsed_seconds:.2f}s")
    print(f"Upserted chunks: {upserted_count:,}")
    print(f"Collection count: {total_count:,}")
    print("\nSample stored record (read back from ChromaDB):")
    print(f"  ID: {stored_id}")
    print(f"  Metadata: {stored_metadata}")
    print(f"  Embedding dimension: {len(stored_embedding)}")
    print(f"  Text preview: {text_preview(stored_text)}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for standalone ChromaDB indexing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "chunks_path",
        nargs="?",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="Path to saved chunk records JSON (default: <project>/storage/chunks.json)",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=None,
        help="Directory with embeddings.npy and embeddings_manifest.json (default: chunks file directory)",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="ChromaDB persistence directory (default: <project>/chroma_data)",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Target ChromaDB collection name (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Maximum chunks per OpenAI request if embeddings must be generated (default: 128)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate loading chunks, reusing/generating embeddings, upserting, and reporting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH_SIZE}")
    if not args.collection.strip():
        parser.error("--collection must be nonblank")

    started = perf_counter()
    try:
        chunks_path = args.chunks_path.expanduser()
        embeddings_dir = (
            args.embeddings_dir.expanduser()
            if args.embeddings_dir is not None
            else chunks_path.parent
        )
        chroma_dir = resolve_chroma_dir(args.chroma_dir)

        chunks, chunks_hash = load_chunks(chunks_path)
        requested_field = (
            TEXT_FIELD_EMBEDDING if args.collection == COLLECTION_NAME_V3 else TEXT_FIELD_AUTO
        )
        resolved_text_field = resolve_text_field(chunks, requested_field)
        embedding_result = load_or_generate_embeddings_with_stats(
            chunks,
            chunks_hash,
            embeddings_dir,
            batch_size=args.batch_size,
            text_field=resolved_text_field,
        )
        collection, upserted_count = index_chunks(
            chunks,
            embedding_result.matrix,
            persist_dir=chroma_dir,
            collection_name=args.collection,
            require_contextual=(resolved_text_field == TEXT_FIELD_EMBEDDING),
        )
        print_index_summary(
            collection,
            chroma_dir=chroma_dir,
            upserted_count=upserted_count,
            sample_id=chunks[0]["chunk_id"],
            embedding_source=embedding_result.source_description,
            generated_count=embedding_result.generated_count,
            reused_count=embedding_result.reused_count,
            api_tokens_used=embedding_result.api_tokens_used,
            elapsed_seconds=perf_counter() - started,
        )
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
