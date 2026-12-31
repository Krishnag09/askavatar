"""Shared local ChromaDB client and collection configuration."""

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_data"
COLLECTION_NAME = "document_chunks"
COLLECTION_NAME_V2 = "document_chunks_v2"
COLLECTION_NAME_V3 = "document_chunks_v3"
NIST_COLLECTION_NAME_V1 = "nist_chunks_v1"
NIST_COLLECTION_NAME_V2 = "nist_chunks_v2"
NIST_COLLECTION_NAME_V3 = "nist_chunks_v3"
DISTANCE_SPACE = "cosine"

# Shared V3 content classification taxonomy (front matter skips LLM contextualization
# and can be optionally filtered out during substantive retrieval).
CONTENT_TYPES: tuple[str, ...] = (
    "cover",
    "dedication",
    "table_of_contents",
    "heading",
    "body",
    "exercise",
)
FRONT_MATTER_CONTENT_TYPES: tuple[str, ...] = (
    "cover",
    "dedication",
    "table_of_contents",
)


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
    collection_name: str = COLLECTION_NAME,
) -> Collection:
    """Return a cosine-distance ChromaDB collection with no built-in embedder.

    Setting ``embedding_function=None`` guarantees Chroma never downloads or runs
    its default local model; our code always passes OpenAI embeddings explicitly.
    Supports versioned collections (e.g. ``document_chunks`` and ``document_chunks_v2``)
    inside the same persistent Chroma directory so V1 and V2 can be compared safely.
    """
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("collection_name must be a nonblank string")

    active_client = client if client is not None else get_chroma_client(persist_dir)
    collection = active_client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"hnsw:space": DISTANCE_SPACE},
    )

    space = (collection.metadata or {}).get("hnsw:space")
    if space is None:
        config = getattr(collection, "configuration_json", None) or {}
        space = (config.get("hnsw") or {}).get("space")
    if space != DISTANCE_SPACE:
        raise ValueError(
            f"Collection {collection_name!r} is configured with distance space "
            f"{space!r}, expected {DISTANCE_SPACE!r}"
        )
    return collection


def text_preview(text: str, max_chars: int = 200) -> str:
    """Collapse whitespace and return a compact single-line preview."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."
