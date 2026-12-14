"""Shared local ChromaDB client and collection configuration."""

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_data"
COLLECTION_NAME = "document_chunks"
DISTANCE_SPACE = "cosine"


def resolve_chroma_dir(persist_dir: Path | str | None = None) -> Path:
    """Resolve the ChromaDB persistence directory.

    When omitted, always resolves to `<project_root>/chroma_data` regardless of
    the caller's current working directory.
    """
    if persist_dir is None:
        return DEFAULT_CHROMA_DIR
    return Path(persist_dir).expanduser().resolve()


def get_chroma_client(persist_dir: Path | str | None = None) -> ClientAPI:
    """Open a local ChromaDB PersistentClient at the resolved storage directory."""
    path = resolve_chroma_dir(persist_dir)
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_chunks_collection(
    persist_dir: Path | str | None = None,
    *,
    client: ClientAPI | None = None,
) -> Collection:
    """Return the cosine-distance `document_chunks` collection with no built-in embedder.

    Setting ``embedding_function=None`` guarantees Chroma never downloads or runs
    its default local model; our code always passes OpenAI embeddings explicitly.
    """
    active_client = client if client is not None else get_chroma_client(persist_dir)
    collection = active_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"hnsw:space": DISTANCE_SPACE},
    )

    space = (collection.metadata or {}).get("hnsw:space")
    if space is None:
        config = getattr(collection, "configuration_json", None) or {}
        space = (config.get("hnsw") or {}).get("space")
    if space != DISTANCE_SPACE:
        raise ValueError(
            f"Collection {COLLECTION_NAME!r} is configured with distance space "
            f"{space!r}, expected {DISTANCE_SPACE!r}"
        )
    return collection


def text_preview(text: str, max_chars: int = 200) -> str:
    """Collapse whitespace and return a compact single-line preview."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."
