"""Embed a user question and retrieve the closest chunks from local ChromaDB.

Supports versioned collections (V1 ``document_chunks``, V2 ``document_chunks_v2``,
V3 ``document_chunks_v3``) and optional retrieval-time context window expansion
(neighbor expansion) via ``--expand-neighbors`` and ``--max-context-tokens``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from chromadb.api.models.Collection import Collection
import numpy as np
from openai import APIError
import tiktoken

from app.embeddings import MODEL_NAME, embed_question, format_openai_error
from app.sources import (
    SourceLocation,
    decode_chunk_locations,
    format_metadata_citation,
)
from app.vector_store import (
    COLLECTION_NAME,
    DEFAULT_CHROMA_DIR,
    DISTANCE_SPACE,
    FRONT_MATTER_CONTENT_TYPES,
    get_chunks_collection,
    resolve_chroma_dir,
    text_preview,
)

DEFAULT_EXPAND_NEIGHBORS = 0
MAX_EXPAND_NEIGHBORS = 2
DEFAULT_MAX_CONTEXT_TOKENS = 3000
_FRONT_MATTER_TYPE_SET: frozenset[str] = frozenset(FRONT_MATTER_CONTENT_TYPES)


def build_metadata_filter(
    *,
    exclude_front_matter: bool = False,
    where: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build an optional ChromaDB ``where`` filter for substantive retrieval.

    When ``exclude_front_matter`` is True, excludes ``cover``, ``dedication``, and
    ``table_of_contents`` records via ``$nin`` while combining cleanly with any
    caller-provided ``where`` clause. Returns ``None`` when no filter is active so
    default retrieval behavior stays completely unchanged.
    """
    front_matter_clause = (
        {"content_type": {"$nin": list(FRONT_MATTER_CONTENT_TYPES)}}
        if exclude_front_matter
        else None
    )
    if front_matter_clause is not None and where is not None:
        return {"$and": [where, front_matter_clause]}
    return front_matter_clause or where


class RetrievedChunk(TypedDict):
    """Direct vector-search match returned by ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float
    locations: NotRequired[list[SourceLocation]]
    citation: NotRequired[str]


class ExpandedChunk(TypedDict):
    """Chunk inside a context window (either a direct match or an expanded neighbor)."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    is_direct_match: bool
    retrieval_rank: int | None
    distance: float | None
    hop_distance: int
    token_count: int
    window_index: int


class ContextWindow(TypedDict):
    """Contiguous group of overlapping direct matches and neighbors in document order."""

    window_index: int
    document_name: str
    best_rank: int
    best_distance: float
    page_numbers: list[int]
    chunks: list[ExpandedChunk]
    context_text: str
    token_count: int


class ExpandedRetrievalResult(TypedDict):
    """Structured result of context window expansion (neighbor expansion)."""

    direct_matches: list[RetrievedChunk]
    windows: list[ContextWindow]
    total_chunks: int
    direct_match_count: int
    expanded_neighbor_count: int
    total_tokens: int
    max_context_tokens: int
    expand_neighbors: int


def _get_token_encoder() -> tiktoken.Encoding | None:
    """Return a local tiktoken encoder if cached, falling back cleanly when offline."""
    try:
        return tiktoken.encoding_for_model(MODEL_NAME)
    except Exception:
        pass
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_context_tokens(text: str, encoder: tiktoken.Encoding | None = None) -> int:
    """Count tokens over original source text for context-budget enforcement."""
    if not text:
        return 0
    if encoder is not None:
        return len(encoder.encode_ordinary(text))
    return max(1, math.ceil(len(text) / 4))


def query_chunks(
    query_embedding: np.ndarray,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    exclude_front_matter: bool = False,
    where: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """Query a named local ChromaDB collection with a precomputed question vector."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    vector = np.asarray(query_embedding, dtype=np.float32)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"Expected a 1D query embedding vector, got shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("Query embedding must contain only finite floating-point values")

    collection = get_chunks_collection(persist_dir, collection_name=collection_name)
    total_count = collection.count()
    if total_count == 0:
        raise ValueError(
            f"Collection {collection_name!r} is empty. "
            "Run indexing first: uv run python -m app.indexing storage/chunks.json"
        )

    metadata_filter = build_metadata_filter(
        exclude_front_matter=exclude_front_matter,
        where=where,
    )
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [vector.tolist()],
        "n_results": min(top_k, total_count),
        "include": ["documents", "metadatas", "distances"],
    }
    if metadata_filter is not None:
        query_kwargs["where"] = metadata_filter

    result = collection.query(**query_kwargs)

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    matches: list[RetrievedChunk] = []
    for chunk_id, text, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=True
    ):
        meta_dict = dict(metadata or {})
        matches.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": meta_dict,
                "distance": float(distance),
                "locations": decode_chunk_locations(meta_dict),
                "citation": format_metadata_citation(meta_dict),
            }
        )
    # Note: Context window expansion (neighbor expansion) runs via
    # ``expand_neighbors_for_matches`` when expand_neighbors > 0, leaving base
    # vector-similarity ranking here completely unchanged.
    return matches


def _chunk_owner_key(metadata: dict[str, Any]) -> str | None:
    """Return the stable source boundary key (``source_id`` when present, else ``document_name``)."""
    source_id = metadata.get("source_id")
    if isinstance(source_id, str) and source_id.strip():
        return source_id
    doc_name = metadata.get("document_name")
    if isinstance(doc_name, str) and doc_name.strip():
        return doc_name
    return None


def _fetch_neighbors_batched(
    matches: Sequence[RetrievedChunk],
    collection: Collection,
    *,
    expand_neighbors: int,
    exclude_front_matter: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch neighbor chunks up to ``expand_neighbors`` hops via batched Chroma ``get()``.

    Implements the batched fetch stage of context window expansion (neighbor expansion):
    - Issues at most one ``collection.get()`` call per hop (no per-chunk N+1 lookups).
    - Never computes additional embeddings for neighbor chunks.
    - Enforces document/source-boundary protection by rejecting any fetched neighbor whose
      ``source_id`` (or legacy ``document_name``) differs from its parent chunk.
    - Optionally excludes front-matter neighbors when ``exclude_front_matter=True``.
    """
    records: dict[str, dict[str, Any]] = {}
    for match in matches:
        records[match["chunk_id"]] = {
            "chunk_id": match["chunk_id"],
            "text": match["text"],
            "metadata": dict(match["metadata"]),
        }

    frontier_ids = [match["chunk_id"] for match in matches]
    for _hop in range(expand_neighbors):
        # Map candidate neighbor_id -> expected owner key of the requesting chunk.
        pending_owner_by_id: dict[str, str] = {}
        next_frontier: list[str] = []

        for current_id in frontier_ids:
            record = records.get(current_id)
            if record is None:
                continue
            meta = record["metadata"]
            owner_key = _chunk_owner_key(meta)
            if owner_key is None:
                continue
            for link_key in ("prev_chunk_id", "next_chunk_id"):
                neighbor_id = meta.get(link_key)
                if not isinstance(neighbor_id, str) or not neighbor_id.strip():
                    continue
                if neighbor_id in records:
                    # Existing chunk already loaded; still guard source match before traversing.
                    if _chunk_owner_key(records[neighbor_id]["metadata"]) == owner_key:
                        next_frontier.append(neighbor_id)
                    continue
                pending_owner_by_id.setdefault(neighbor_id, owner_key)

        if not pending_owner_by_id:
            break

        batch_ids = list(pending_owner_by_id.keys())
        fetched = collection.get(ids=batch_ids, include=["documents", "metadatas"])
        fetched_ids = fetched.get("ids") or []
        fetched_docs = fetched.get("documents") or []
        fetched_metas = fetched.get("metadatas") or []

        for chunk_id, doc_text, metadata in zip(
            fetched_ids, fetched_docs, fetched_metas, strict=True
        ):
            meta_dict = dict(metadata or {})
            expected_owner = pending_owner_by_id.get(chunk_id)
            # Never expand across source/document boundaries even if metadata links are malformed.
            if _chunk_owner_key(meta_dict) != expected_owner:
                continue
            # Keep front matter excluded from expanded context windows when filtering is active.
            if exclude_front_matter and meta_dict.get("content_type") in _FRONT_MATTER_TYPE_SET:
                continue
            if not isinstance(doc_text, str):
                continue
            records[chunk_id] = {
                "chunk_id": chunk_id,
                "text": doc_text,
                "metadata": meta_dict,
            }
            next_frontier.append(chunk_id)

        frontier_ids = next_frontier

    return records


def _same_document_neighbor(
    record: dict[str, Any],
    link_key: str,
    records: dict[str, dict[str, Any]],
) -> str | None:
    """Return a validated same-source neighbor ID from ``records``, or None."""
    neighbor_id = record["metadata"].get(link_key)
    if not isinstance(neighbor_id, str) or neighbor_id not in records:
        return None
    if _chunk_owner_key(records[neighbor_id]["metadata"]) != _chunk_owner_key(record["metadata"]):
        return None
    return neighbor_id


def _select_chunks_within_budget(
    matches: Sequence[RetrievedChunk],
    records: dict[str, dict[str, Any]],
    *,
    expand_neighbors: int,
    max_context_tokens: int,
    encoder: tiktoken.Encoding | None,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Select direct matches first, then neighbors by hop and rank, within token budget.

    Part of context window expansion (neighbor expansion):
    - Counts tokens strictly over original source ``text`` (never ``contextual_summary``).
    - Prioritizes original search matches (ranks 1..K) before allocating budget to neighbors.
    - Deduplicates by ``chunk_id`` while preserving direct-match rank and cosine distance.
    - Only expands hop 2 from hop-1 neighbors that were accepted into the budget so
      windows never contain missing interior gaps.
    """
    selected: dict[str, dict[str, Any]] = {}
    used_tokens = 0
    accepted_anchors: list[tuple[int, str]] = []

    # Pass 1: Prioritize original direct matches in retrieval rank order.
    for rank, match in enumerate(matches, start=1):
        chunk_id = match["chunk_id"]
        if chunk_id in selected:
            continue
        token_count = estimate_context_tokens(match["text"], encoder)
        if used_tokens + token_count > max_context_tokens:
            continue
        selected[chunk_id] = {
            "chunk_id": chunk_id,
            "text": match["text"],
            "metadata": dict(match["metadata"]),
            "is_direct_match": True,
            "retrieval_rank": rank,
            "distance": float(match["distance"]),
            "hop_distance": 0,
            "token_count": token_count,
        }
        used_tokens += token_count
        accepted_anchors.append((rank, chunk_id))

    # Pass 2: Expand neighbors hop-by-hop (depth 1, then depth 2) in rank priority order.
    # Track outward-directional chain heads per anchor so hop 2 walks strictly outward
    # (prev -> prev, next -> next) without creating disconnected holes.
    directional_frontier: list[tuple[int, str, str]] = []
    for rank, anchor_id in accepted_anchors:
        directional_frontier.append((rank, anchor_id, "prev_chunk_id"))
        directional_frontier.append((rank, anchor_id, "next_chunk_id"))

    for hop in range(1, expand_neighbors + 1):
        next_directional_frontier: list[tuple[int, str, str]] = []
        for rank, current_id, link_key in directional_frontier:
            current_record = records.get(current_id)
            if current_record is None:
                continue
            neighbor_id = _same_document_neighbor(current_record, link_key, records)
            if neighbor_id is None:
                continue

            if neighbor_id in selected:
                # Already selected (e.g., direct match or overlapping window); continue outward.
                next_directional_frontier.append((rank, neighbor_id, link_key))
                continue

            neighbor_record = records[neighbor_id]
            token_count = estimate_context_tokens(neighbor_record["text"], encoder)
            if used_tokens + token_count > max_context_tokens:
                continue

            selected[neighbor_id] = {
                "chunk_id": neighbor_id,
                "text": neighbor_record["text"],
                "metadata": dict(neighbor_record["metadata"]),
                "is_direct_match": False,
                "retrieval_rank": None,
                "distance": None,
                "hop_distance": hop,
                "token_count": token_count,
            }
            used_tokens += token_count
            next_directional_frontier.append((rank, neighbor_id, link_key))

        directional_frontier = next_directional_frontier

    return selected, used_tokens


def _group_and_order_windows(
    selected: dict[str, dict[str, Any]],
) -> list[ContextWindow]:
    """Group overlapping selected chunks into contiguous windows in document order.

    Completes context window expansion (neighbor expansion):
    - Connected chunks linked via same-document ``prev_chunk_id`` / ``next_chunk_id``
      merge into one deduplicated window.
    - Within each window, chunks follow exact document order (head -> tail via
      ``next_chunk_id``, with a cycle guard and ``(page_number, start_char)`` fallback).
    - Windows are ordered by their highest-ranked (lowest ``retrieval_rank``) match.
    - ``context_text`` concatenates strictly original source text, excluding summaries.
    """
    if not selected:
        return []

    # Build undirected same-source adjacency among selected chunks to find overlapping windows.
    adjacency: dict[str, set[str]] = {cid: set() for cid in selected}
    for cid, item in selected.items():
        owner_key = _chunk_owner_key(item["metadata"])
        for link_key in ("prev_chunk_id", "next_chunk_id"):
            neighbor_id = item["metadata"].get(link_key)
            if (
                isinstance(neighbor_id, str)
                and neighbor_id in selected
                and _chunk_owner_key(selected[neighbor_id]["metadata"]) == owner_key
            ):
                adjacency[cid].add(neighbor_id)
                adjacency[neighbor_id].add(cid)

    visited: set[str] = set()
    raw_windows: list[tuple[int, float, list[dict[str, Any]]]] = []

    for start_id in selected:
        if start_id in visited:
            continue
        component_ids: set[str] = set()
        stack = [start_id]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component_ids.add(node)
            stack.extend(adjacency[node] - visited)

        # Find the window head (chunk whose prev_chunk_id is outside this component)
        # and walk forward via next_chunk_id to restore exact document order.
        heads = [
            cid
            for cid in component_ids
            if selected[cid]["metadata"].get("prev_chunk_id") not in component_ids
        ]
        heads.sort(
            key=lambda cid: (
                selected[cid]["metadata"].get("page_number", 0),
                selected[cid]["metadata"].get("chunk_index", 0),
                selected[cid]["metadata"].get("start_char", 0),
                cid,
            )
        )

        ordered_items: list[dict[str, Any]] = []
        seen_in_walk: set[str] = set()
        for head in heads:
            curr: str | None = head
            while curr is not None and curr in component_ids and curr not in seen_in_walk:
                seen_in_walk.add(curr)
                ordered_items.append(selected[curr])
                nxt = selected[curr]["metadata"].get("next_chunk_id")
                curr = nxt if isinstance(nxt, str) and nxt in component_ids else None

        # Append any remaining items (defensive guard against cyclic/broken links).
        remaining = [selected[cid] for cid in component_ids - seen_in_walk]
        remaining.sort(
            key=lambda item: (
                item["metadata"].get("page_number", 0),
                item["metadata"].get("chunk_index", 0),
                item["metadata"].get("start_char", 0),
                item["chunk_id"],
            )
        )
        ordered_items.extend(remaining)

        direct_ranks = [
            item["retrieval_rank"]
            for item in ordered_items
            if item["retrieval_rank"] is not None
        ]
        direct_distances = [
            item["distance"]
            for item in ordered_items
            if item["distance"] is not None
        ]
        best_rank = min(direct_ranks) if direct_ranks else 10**9
        best_distance = min(direct_distances) if direct_distances else float("inf")
        raw_windows.append((best_rank, best_distance, ordered_items))

    raw_windows.sort(key=lambda entry: (entry[0], entry[1]))

    windows: list[ContextWindow] = []
    for window_idx, (best_rank, best_distance, items) in enumerate(raw_windows, start=1):
        expanded_chunks: list[ExpandedChunk] = [
            {
                "chunk_id": item["chunk_id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "is_direct_match": item["is_direct_match"],
                "retrieval_rank": item["retrieval_rank"],
                "distance": item["distance"],
                "hop_distance": item["hop_distance"],
                "token_count": item["token_count"],
                "window_index": window_idx,
            }
            for item in items
        ]
        page_numbers = sorted(
            {
                item["metadata"]["page_number"]
                for item in items
                if type(item["metadata"].get("page_number")) is int
            }
        )
        doc_name = str(items[0]["metadata"].get("document_name", "unknown"))
        # Context text uses ONLY original source text, never generated contextual summaries.
        context_text = "\n\n".join(item["text"] for item in items)
        window_tokens = sum(item["token_count"] for item in items)
        windows.append(
            {
                "window_index": window_idx,
                "document_name": doc_name,
                "best_rank": best_rank,
                "best_distance": best_distance,
                "page_numbers": page_numbers,
                "chunks": expanded_chunks,
                "context_text": context_text,
                "token_count": window_tokens,
            }
        )

    return windows


def expand_neighbors_for_matches(
    matches: Sequence[RetrievedChunk],
    collection: Collection,
    *,
    expand_neighbors: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    exclude_front_matter: bool = False,
) -> ExpandedRetrievalResult:
    """Perform context window expansion (neighbor expansion) around direct vector matches.

    Args:
        matches: Ranked direct matches from vector similarity search.
        collection: ChromaDB collection storing chunks and ``prev_chunk_id``/``next_chunk_id``
            metadata (works independently on V2 and V3 collections).
        expand_neighbors: Neighbor hop depth (0, 1, or 2).
        max_context_tokens: Maximum token budget across all selected chunks (original text).
        exclude_front_matter: If True, do not expand into front-matter neighbors.

    Returns:
        ``ExpandedRetrievalResult`` with grouped, document-ordered context windows.
    """
    if expand_neighbors not in (0, 1, 2):
        raise ValueError(f"expand_neighbors must be 0, 1, or {MAX_EXPAND_NEIGHBORS}")
    if max_context_tokens < 1:
        raise ValueError("max_context_tokens must be at least 1")

    encoder = _get_token_encoder()
    records = _fetch_neighbors_batched(
        matches,
        collection,
        expand_neighbors=expand_neighbors,
        exclude_front_matter=exclude_front_matter,
    )
    selected, total_tokens = _select_chunks_within_budget(
        matches,
        records,
        expand_neighbors=expand_neighbors,
        max_context_tokens=max_context_tokens,
        encoder=encoder,
    )
    windows = _group_and_order_windows(selected)
    direct_count = sum(1 for item in selected.values() if item["is_direct_match"])
    neighbor_count = len(selected) - direct_count

    return {
        "direct_matches": list(matches),
        "windows": windows,
        "total_chunks": len(selected),
        "direct_match_count": direct_count,
        "expanded_neighbor_count": neighbor_count,
        "total_tokens": total_tokens,
        "max_context_tokens": max_context_tokens,
        "expand_neighbors": expand_neighbors,
    }


def query_chunks_with_expansion(
    query_embedding: np.ndarray,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    expand_neighbors: int = DEFAULT_EXPAND_NEIGHBORS,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    exclude_front_matter: bool = False,
    where: dict[str, Any] | None = None,
) -> ExpandedRetrievalResult:
    """Run vector search and apply context window expansion (neighbor expansion)."""
    if expand_neighbors not in (0, 1, 2):
        raise ValueError(f"expand_neighbors must be 0, 1, or {MAX_EXPAND_NEIGHBORS}")
    if max_context_tokens < 1:
        raise ValueError("max_context_tokens must be at least 1")

    matches = query_chunks(
        query_embedding,
        top_k=top_k,
        persist_dir=persist_dir,
        collection_name=collection_name,
        exclude_front_matter=exclude_front_matter,
        where=where,
    )
    collection = get_chunks_collection(persist_dir, collection_name=collection_name)
    return expand_neighbors_for_matches(
        matches,
        collection,
        expand_neighbors=expand_neighbors,
        max_context_tokens=max_context_tokens,
        exclude_front_matter=exclude_front_matter,
    )


def retrieve_chunks(
    question: str,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    exclude_front_matter: bool = False,
    where: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """Embed a question with MODEL_NAME and return the top-k matching chunks."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonblank string")

    collection = get_chunks_collection(persist_dir, collection_name=collection_name)
    if collection.count() == 0:
        raise ValueError(
            f"Collection {collection_name!r} is empty. "
            "Run indexing first: uv run python -m app.indexing storage/chunks.json"
        )

    question_embedding = embed_question(question)
    return query_chunks(
        question_embedding,
        top_k=top_k,
        persist_dir=persist_dir,
        collection_name=collection_name,
        exclude_front_matter=exclude_front_matter,
        where=where,
    )


def retrieve_with_expansion(
    question: str,
    top_k: int = 5,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
    expand_neighbors: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    exclude_front_matter: bool = False,
    where: dict[str, Any] | None = None,
) -> ExpandedRetrievalResult:
    """Embed a question and return top-k matches with context window expansion (neighbor expansion)."""
    if expand_neighbors not in (0, 1, 2):
        raise ValueError(f"expand_neighbors must be 0, 1, or {MAX_EXPAND_NEIGHBORS}")
    if max_context_tokens < 1:
        raise ValueError("max_context_tokens must be at least 1")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonblank string")

    collection = get_chunks_collection(persist_dir, collection_name=collection_name)
    if collection.count() == 0:
        raise ValueError(
            f"Collection {collection_name!r} is empty. "
            "Run indexing first: uv run python -m app.indexing storage/chunks.json"
        )

    question_embedding = embed_question(question)
    return query_chunks_with_expansion(
        question_embedding,
        top_k=top_k,
        persist_dir=persist_dir,
        collection_name=collection_name,
        expand_neighbors=expand_neighbors,
        max_context_tokens=max_context_tokens,
        exclude_front_matter=exclude_front_matter,
        where=where,
    )


def print_retrieval_results(
    question: str,
    question_embedding: np.ndarray,
    matches: list[RetrievedChunk],
    *,
    chroma_dir: Path,
    collection_count: int,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Print the question vector shape and ranked ChromaDB matches."""
    print(f"ChromaDB directory: {chroma_dir}")
    print(f"Collection: {collection_name} ({collection_count:,} chunks, distance: {DISTANCE_SPACE})")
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
        source_type = metadata.get("source_type")
        page_number = metadata.get("page_number")
        print(f"{rank}. ID: {match['chunk_id']}")
        if source_type and source_type != "pdf":
            citation = match.get("citation") or format_metadata_citation(metadata)
            print(f"   Citation: {citation} | Distance: {match['distance']:.6f}")
            if metadata.get("canonical_url"):
                print(f"   Canonical URL: {metadata['canonical_url']}")
        else:
            print(
                f"   Document: {document_name} | Page: {page_number if page_number is not None else '?'} | "
                f"Distance: {match['distance']:.6f}"
            )
        print(f"   Text preview: {text_preview(match['text'])}")


def print_expanded_retrieval_results(
    question: str,
    question_embedding: np.ndarray,
    expanded: ExpandedRetrievalResult,
    *,
    chroma_dir: Path,
    collection_count: int,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Print grouped context windows from context window expansion (neighbor expansion)."""
    print(f"ChromaDB directory: {chroma_dir}")
    print(f"Collection: {collection_name} ({collection_count:,} chunks, distance: {DISTANCE_SPACE})")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Question: {question}")
    print(f"Question embedding shape: {question_embedding.shape}")
    print(
        f"Context window expansion (neighbor expansion): depth={expanded['expand_neighbors']} | "
        f"direct={expanded['direct_match_count']} | neighbors={expanded['expanded_neighbor_count']} | "
        f"total={expanded['total_chunks']} chunks | "
        f"tokens={expanded['total_tokens']:,}/{expanded['max_context_tokens']:,}"
    )
    print(
        "Distance note: Chroma returns cosine distance (1 - cosine similarity). "
        "Lower cosine distance means a closer match (0.0 is identical)."
    )

    print(f"\nContext Windows ({len(expanded['windows'])} grouped window(s)):")
    for window in expanded["windows"]:
        pages_str = ", ".join(str(p) for p in window["page_numbers"]) or "?"
        print(
            f"\n=== Window {window['window_index']} | Document: {window['document_name']} | "
            f"Pages: [{pages_str}] | Best rank: #{window['best_rank']} "
            f"(dist={window['best_distance']:.6f}) | Tokens: {window['token_count']:,} ==="
        )
        for chunk in window["chunks"]:
            meta = chunk["metadata"]
            page_number = meta.get("page_number")
            if chunk["is_direct_match"]:
                role = (
                    f"[DIRECT MATCH | rank #{chunk['retrieval_rank']} | "
                    f"dist={chunk['distance']:.6f}]"
                )
            else:
                role = f"[NEIGHBOR | hop={chunk['hop_distance']}]"
            if meta.get("source_type") and meta.get("source_type") != "pdf":
                loc_label = format_metadata_citation(meta)
            else:
                loc_label = f"Page {page_number if page_number is not None else '?'}"
            print(f"  {role} {loc_label} | ID: {chunk['chunk_id']} ({chunk['token_count']} tok)")
            print(f"    Text preview: {text_preview(chunk['text'])}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for standalone vector retrieval."""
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
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Target ChromaDB collection name (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--expand-neighbors",
        type=int,
        choices=(0, 1, 2),
        default=DEFAULT_EXPAND_NEIGHBORS,
        help=(
            "Depth for context window expansion (neighbor expansion): "
            "0 disables expansion (default), 1 or 2 fetches surrounding chunks"
        ),
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help=(
            "Maximum token budget across direct matches and expanded neighbors "
            f"(default: {DEFAULT_MAX_CONTEXT_TOKENS})"
        ),
    )
    parser.add_argument(
        "--exclude-front-matter",
        action="store_true",
        help="Exclude cover, dedication, and table_of_contents chunks via ChromaDB metadata filtering",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate collection validation, question embedding, search, and optional expansion."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.question.strip():
        parser.error("question must be nonblank")
    if not args.collection.strip():
        parser.error("--collection must be nonblank")
    if args.max_context_tokens < 1:
        parser.error("--max-context-tokens must be at least 1")

    try:
        chroma_dir = resolve_chroma_dir(args.chroma_dir)
        collection = get_chunks_collection(chroma_dir, collection_name=args.collection)
        collection_count = collection.count()
        if collection_count == 0:
            raise ValueError(
                f"Collection {args.collection!r} is empty. "
                "Run indexing first: uv run python -m app.indexing storage/chunks.json"
            )

        question_embedding = embed_question(args.question)
        if args.expand_neighbors > 0:
            expanded = query_chunks_with_expansion(
                question_embedding,
                top_k=args.top_k,
                persist_dir=chroma_dir,
                collection_name=args.collection,
                expand_neighbors=args.expand_neighbors,
                max_context_tokens=args.max_context_tokens,
                exclude_front_matter=args.exclude_front_matter,
            )
            print_expanded_retrieval_results(
                args.question,
                question_embedding,
                expanded,
                chroma_dir=chroma_dir,
                collection_count=collection_count,
                collection_name=args.collection,
            )
        else:
            matches = query_chunks(
                question_embedding,
                top_k=args.top_k,
                persist_dir=chroma_dir,
                collection_name=args.collection,
                exclude_front_matter=args.exclude_front_matter,
            )
            print_retrieval_results(
                args.question,
                question_embedding,
                matches,
                chroma_dir=chroma_dir,
                collection_count=collection_count,
                collection_name=args.collection,
            )
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
