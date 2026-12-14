"""Index document chunks and their embeddings into local ChromaDB."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from chromadb.api.models.Collection import Collection
from openai import APIError

from app.chunking import ChunkRecord
from app.embeddings import (
    MANIFEST_NAME,
    MATRIX_NAME,
    MAX_BATCH_SIZE,
    MODEL_NAME,
    embed_chunks,
    format_openai_error,
    load_chunks,
    load_saved,
    validate_matrix,
)
from app.vector_store import (
    COLLECTION_NAME,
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


def build_chunk_metadata(chunk: ChunkRecord) -> dict[str, str | int]:
    """Extract and validate Chroma-compatible metadata for a chunk record."""
    document_name = chunk.get("document_name")
    page_number = chunk.get("page_number")
    if not isinstance(document_name, str) or not document_name.strip():
        raise ValueError(f"Chunk {chunk['chunk_id']!r} requires a nonblank document_name")
    if type(page_number) is not int or page_number < 1:
        raise ValueError(f"Chunk {chunk['chunk_id']!r} requires a positive integer page_number")

    metadata: dict[str, str | int] = {
        "document_name": document_name,
        "page_number": page_number,
    }
    for field in ("start_char", "end_char"):
        value = chunk.get(field)
        if type(value) is int:
            metadata[field] = value
    return metadata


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


def index_chunks(
    chunks: Sequence[ChunkRecord],
    embeddings: np.ndarray,
    *,
    persist_dir: Path | str | None = None,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
) -> tuple[Collection, int]:
    """Upsert chunks and aligned embeddings into the local ChromaDB collection."""
    if not chunks:
        raise ValueError("Cannot index an empty sequence of chunks")
    if upsert_batch_size < 1:
        raise ValueError("upsert_batch_size must be at least 1")

    dimension = embeddings.shape[1] if embeddings.ndim == 2 else 0
    validate_matrix(embeddings, len(chunks), dimension)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID {chunk_id!r}")
        seen_ids.add(chunk_id)
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append(build_chunk_metadata(chunk))

    client = get_chroma_client(persist_dir)
    collection = get_chunks_collection(client=client)
    step = min(upsert_batch_size, client.get_max_batch_size())

    for start in range(0, len(chunks), step):
        end = min(start + step, len(chunks))
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection, len(chunks)


def print_index_summary(
    collection: Collection,
    *,
    chroma_dir: Path,
    upserted_count: int,
    sample_id: str,
    embedding_source: str,
) -> None:
    """Print collection stats and inspect one stored record read back from ChromaDB."""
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
    print(f"Collection: {COLLECTION_NAME} (distance: {DISTANCE_SPACE})")
    print(f"Embeddings: {embedding_source}")
    print(f"Upserted chunks: {upserted_count}")
    print(f"Collection count: {total_count}")
    print("\nSample stored record (read back from ChromaDB):")
    print(f"  ID: {stored_id}")
    print(f"  Metadata: {stored_metadata}")
    print(f"  Embedding dimension: {len(stored_embedding)}")
    print(f"  Text preview: {text_preview(stored_text)}")


def main() -> None:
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
        "--batch-size",
        type=int,
        default=128,
        help="Maximum chunks per OpenAI request if embeddings must be generated (default: 128)",
    )
    args = parser.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH_SIZE}")

    try:
        chunks_path = args.chunks_path.expanduser()
        embeddings_dir = (
            args.embeddings_dir.expanduser()
            if args.embeddings_dir is not None
            else chunks_path.parent
        )
        chroma_dir = resolve_chroma_dir(args.chroma_dir)

        chunks, chunks_hash = load_chunks(chunks_path)
        embeddings, embedding_source = load_or_generate_embeddings(
            chunks,
            chunks_hash,
            embeddings_dir,
            batch_size=args.batch_size,
        )
        collection, upserted_count = index_chunks(chunks, embeddings, persist_dir=chroma_dir)
        print_index_summary(
            collection,
            chroma_dir=chroma_dir,
            upserted_count=upserted_count,
            sample_id=chunks[0]["chunk_id"],
            embedding_source=embedding_source,
        )
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
