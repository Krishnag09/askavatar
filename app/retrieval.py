"""Embed a user question and retrieve the closest chunks from local ChromaDB."""

import argparse
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from openai import APIError

from app.embeddings import MODEL_NAME, embed_question, format_openai_error
from app.vector_store import (
    COLLECTION_NAME,
    DEFAULT_CHROMA_DIR,
    DISTANCE_SPACE,
    get_chunks_collection,
    resolve_chroma_dir,
    text_preview,
)


class RetrievedChunk(TypedDict):
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float


def query_chunks(
    query_embedding: np.ndarray,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
) -> list[RetrievedChunk]:
    """Query the local ChromaDB collection with a precomputed question vector."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    vector = np.asarray(query_embedding, dtype=np.float32)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"Expected a 1D query embedding vector, got shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("Query embedding must contain only finite floating-point values")

    collection = get_chunks_collection(persist_dir)
    total_count = collection.count()
    if total_count == 0:
        raise ValueError(
            f"Collection {COLLECTION_NAME!r} is empty. "
            "Run indexing first: uv run python -m app.indexing storage/chunks.json"
        )

    result = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(top_k, total_count),
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    matches: list[RetrievedChunk] = []
    for chunk_id, text, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=True
    ):
        matches.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": dict(metadata or {}),
                "distance": float(distance),
            }
        )
    return matches


def retrieve_chunks(
    question: str,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
) -> list[RetrievedChunk]:
    """Embed a question with MODEL_NAME and return the top-k matching chunks."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonblank string")

    collection = get_chunks_collection(persist_dir)
    if collection.count() == 0:
        raise ValueError(
            f"Collection {COLLECTION_NAME!r} is empty. "
            "Run indexing first: uv run python -m app.indexing storage/chunks.json"
        )

    question_embedding = embed_question(question)
    return query_chunks(question_embedding, top_k=top_k, persist_dir=persist_dir)


def print_retrieval_results(
    question: str,
    question_embedding: np.ndarray,
    matches: list[RetrievedChunk],
    *,
    chroma_dir: Path,
    collection_count: int,
) -> None:
    """Print the question vector shape and ranked ChromaDB matches."""
    print(f"ChromaDB directory: {chroma_dir}")
    print(f"Collection: {COLLECTION_NAME} ({collection_count} chunks, distance: {DISTANCE_SPACE})")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Question: {question}")
    print(f"Question embedding shape: {question_embedding.shape}")
    print(
        "Distance note: Chroma returns cosine distance (1 - cosine similarity). "
        "Lower cosine distance means a closer match (0.0 is identical)."
    )
    print(f"\nTop {len(matches)} matches:")
    for rank, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        document_name = metadata.get("document_name", "unknown")
        page_number = metadata.get("page_number", "?")
        print(f"{rank}. ID: {match['chunk_id']}")
        print(
            f"   Document: {document_name} | Page: {page_number} | "
            f"Distance: {match['distance']:.6f}"
        )
        print(f"   Text preview: {text_preview(match['text'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to embed and search against indexed chunks")
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Number of closest chunks to return (default: 5)",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="ChromaDB persistence directory (default: <project>/chroma_data)",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.question.strip():
        parser.error("question must be nonblank")

    try:
        chroma_dir = resolve_chroma_dir(args.chroma_dir)
        collection = get_chunks_collection(chroma_dir)
        collection_count = collection.count()
        if collection_count == 0:
            raise ValueError(
                f"Collection {COLLECTION_NAME!r} is empty. "
                "Run indexing first: uv run python -m app.indexing storage/chunks.json"
            )

        question_embedding = embed_question(args.question)
        matches = query_chunks(question_embedding, top_k=args.top_k, persist_dir=chroma_dir)
        print_retrieval_results(
            args.question,
            question_embedding,
            matches,
            chroma_dir=chroma_dir,
            collection_count=collection_count,
        )
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
