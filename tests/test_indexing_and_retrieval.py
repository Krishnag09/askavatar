"""Offline tests for embedding verification, ChromaDB indexing, persistence, and retrieval."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import chromadb
import numpy as np
import pytest

from app.chunking import ChunkRecord, chunk_pages, chunk_pages_recursive
from app.cli import write_json
from app.embeddings import (
    MANIFEST_NAME,
    MATRIX_NAME,
    load_chunks,
    load_saved,
    save_embeddings,
    try_load_cached_embeddings,
)
from app.indexing import (
    build_chunk_metadata,
    index_chunks,
    load_or_generate_embeddings,
    load_or_generate_embeddings_with_stats,
)
from app.ingestion import extract_pdf_text
from app.preprocessing import preprocess_pages
from app.retrieval import query_chunks, retrieve_chunks
from app.vector_store import (
    COLLECTION_NAME,
    COLLECTION_NAME_V2,
    PROJECT_ROOT,
    get_chunks_collection,
    resolve_chroma_dir,
)

SAMPLE_PDF = Path(__file__).resolve().parent / "fixtures" / "sample_manual.pdf"


@pytest.fixture()
def sample_chunks_file(tmp_path: Path) -> tuple[Path, list[ChunkRecord], str]:
    pages = extract_pdf_text(SAMPLE_PDF)
    chunks = chunk_pages(pages, chunk_size=800, overlap=150)
    chunks_path = tmp_path / "chunks.json"
    write_json(chunks_path, chunks, source=SAMPLE_PDF, overwrite=True)
    loaded, chunks_hash = load_chunks(chunks_path)
    return chunks_path, loaded, chunks_hash


def _deterministic_vectors(chunks: list[ChunkRecord]) -> np.ndarray:
    """Create deterministic unit-length 4D vectors keyed by page number."""
    # Distinct directions so cosine distances between pages are predictable.
    basis = {
        1: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        4: np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        5: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    rows = []
    for index, chunk in enumerate(chunks):
        vec = basis[chunk["page_number"]].copy()
        # Small deterministic tie-breaker per chunk index while keeping unit norm.
        vec[(chunk["page_number"] + index) % 4] += 0.05 * (index + 1)
        vec /= np.linalg.norm(vec)
        rows.append(vec)
    return np.asarray(rows, dtype=np.float32)


def test_saved_embeddings_verification_and_mismatch_detection(
    tmp_path: Path, sample_chunks_file: tuple[Path, list[ChunkRecord], str]
) -> None:
    chunks_path, chunks, chunks_hash = sample_chunks_file
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    matrix = _deterministic_vectors(chunks)

    saved = save_embeddings(tmp_path, chunks_path, matrix, chunk_ids, chunks_hash, overwrite=True)
    assert np.allclose(saved, matrix)

    # Wrong chunks hash is rejected.
    with pytest.raises(ValueError, match="SHA-256"):
        load_saved(tmp_path, chunk_ids, "0" * 64)

    # Wrong model in manifest is rejected.
    manifest_path = tmp_path / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["model"] = "some-other-model"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest model"):
        load_saved(tmp_path, chunk_ids, chunks_hash)


def test_load_or_generate_reuses_verified_or_falls_back(
    tmp_path: Path, sample_chunks_file: tuple[Path, list[ChunkRecord], str]
) -> None:
    chunks_path, chunks, chunks_hash = sample_chunks_file
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    matrix = _deterministic_vectors(chunks)
    save_embeddings(tmp_path, chunks_path, matrix, chunk_ids, chunks_hash, overwrite=True)

    # Verified saved embeddings are reused without calling embed_chunks.
    with patch("app.indexing.embed_chunks") as mock_embed:
        loaded, source = load_or_generate_embeddings(chunks, chunks_hash, tmp_path)
        assert not mock_embed.called
        assert "reused verified saved embeddings" in source
        assert np.allclose(loaded, matrix)

    # Corrupting embeddings.npy forces fallback to embed_chunks.
    (tmp_path / MATRIX_NAME).write_bytes(b"corrupted")
    with patch("app.indexing.embed_chunks", return_value=matrix) as mock_embed:
        regenerated, source = load_or_generate_embeddings(chunks, chunks_hash, tmp_path)
        assert mock_embed.called
        assert "generated with OpenAI" in source
        assert np.allclose(regenerated, matrix)


def test_indexing_upsert_idempotency_and_persistence(
    tmp_path: Path, sample_chunks_file: tuple[Path, list[ChunkRecord], str]
) -> None:
    _, chunks, _ = sample_chunks_file
    matrix = _deterministic_vectors(chunks)
    chroma_dir = tmp_path / "chroma_test"

    col1, upserted1 = index_chunks(chunks, matrix, persist_dir=chroma_dir)
    assert upserted1 == len(chunks)
    assert col1.count() == len(chunks)

    # Re-indexing the same chunks must not duplicate records.
    col2, upserted2 = index_chunks(chunks, matrix, persist_dir=chroma_dir)
    assert upserted2 == len(chunks)
    assert col2.count() == len(chunks)

    # Opening a fresh PersistentClient sees the exact persisted records and metadata.
    reopened = get_chunks_collection(chroma_dir)
    assert reopened.count() == len(chunks)
    assert reopened.metadata["hnsw:space"] == "cosine"

    sample = reopened.get(
        ids=[chunks[0]["chunk_id"]],
        include=["documents", "metadatas", "embeddings"],
    )
    assert sample["ids"] == [chunks[0]["chunk_id"]]
    assert sample["documents"] == [chunks[0]["text"]]
    assert sample["metadatas"][0]["document_name"] == "sample_manual.pdf"
    assert sample["metadatas"][0]["page_number"] == chunks[0]["page_number"]
    assert len(sample["embeddings"][0]) == matrix.shape[1]


def test_query_and_retrieve_cosine_distance_ordering(
    tmp_path: Path, sample_chunks_file: tuple[Path, list[ChunkRecord], str]
) -> None:
    _, chunks, _ = sample_chunks_file
    chroma_dir = tmp_path / "chroma_query"

    # Use 3 chunks with exact known geometry: identical (0.0), orthogonal (1.0), opposite (2.0).
    three_chunks = chunks[:3]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    index_chunks(three_chunks, vectors, persist_dir=chroma_dir)

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matches = query_chunks(query_vec, top_k=3, persist_dir=chroma_dir)

    assert [m["chunk_id"] for m in matches] == [c["chunk_id"] for c in three_chunks]
    assert matches[0]["text"] == three_chunks[0]["text"]
    assert matches[0]["metadata"]["page_number"] == three_chunks[0]["page_number"]
    assert matches[0]["distance"] == pytest.approx(0.0, abs=1e-4)
    assert matches[1]["distance"] == pytest.approx(1.0, abs=1e-4)
    assert matches[2]["distance"] == pytest.approx(2.0, abs=1e-4)

    # retrieve_chunks embeds via embed_question and returns matching records.
    with patch("app.retrieval.embed_question", return_value=query_vec) as mock_q:
        retrieved = retrieve_chunks("test question", top_k=2, persist_dir=chroma_dir)
        assert mock_q.called
        assert len(retrieved) == 2
        assert retrieved[0]["chunk_id"] == three_chunks[0]["chunk_id"]


def test_retrieve_empty_collection_fails_without_openai_call(tmp_path: Path) -> None:
    empty_dir = tmp_path / "chroma_empty"
    with patch("app.retrieval.embed_question") as mock_q:
        with pytest.raises(ValueError, match="is empty"):
            retrieve_chunks("Any question", top_k=3, persist_dir=empty_dir)
        assert not mock_q.called


def test_default_chroma_dir_is_working_directory_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_chroma_dir(None) == PROJECT_ROOT / "chroma_data"


def test_non_cosine_collection_is_rejected(tmp_path: Path) -> None:
    bad_dir = tmp_path / "chroma_l2"
    client = chromadb.PersistentClient(path=str(bad_dir))
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"hnsw:space": "l2"},
    )
    with pytest.raises(ValueError, match="expected 'cosine'"):
        get_chunks_collection(bad_dir)


def test_v2_metadata_preservation_separate_collections_and_retrieval_isolation(
    tmp_path: Path,
) -> None:
    raw_pages = extract_pdf_text(SAMPLE_PDF)
    cleaned_pages = preprocess_pages(raw_pages).pages

    v1_chunks = chunk_pages(raw_pages, chunk_size=800, overlap=150)
    v2_chunks = chunk_pages_recursive(cleaned_pages, chunk_size=500, overlap=0)
    assert len(v1_chunks) != len(v2_chunks)

    v1_vectors = _deterministic_vectors(v1_chunks)
    v2_vectors = _deterministic_vectors(v2_chunks)
    chroma_dir = tmp_path / "chroma_versioned"

    # Index V1 into default collection and V2 into separate versioned collection.
    v1_col, v1_upserted = index_chunks(v1_chunks, v1_vectors, persist_dir=chroma_dir)
    v2_col, v2_upserted = index_chunks(
        v2_chunks,
        v2_vectors,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
    )

    assert v1_col.name == COLLECTION_NAME
    assert v2_col.name == COLLECTION_NAME_V2
    assert v1_upserted == len(v1_chunks)
    assert v2_upserted == len(v2_chunks)
    assert v1_col.count() == len(v1_chunks)
    assert v2_col.count() == len(v2_chunks)

    # Re-indexing V2 is idempotent and leaves V1 completely untouched.
    v2_col_again, _ = index_chunks(
        v2_chunks,
        v2_vectors,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
    )
    assert v2_col_again.count() == len(v2_chunks)
    assert get_chunks_collection(chroma_dir, collection_name=COLLECTION_NAME).count() == len(v1_chunks)

    # Verify V2 Chroma metadata preserves paragraph provenance and neighbor links losslessly.
    reopened_v2 = get_chunks_collection(chroma_dir, collection_name=COLLECTION_NAME_V2)
    assert reopened_v2.metadata["hnsw:space"] == "cosine"
    first_chunk = v2_chunks[0]
    second_chunk = v2_chunks[1]
    stored = reopened_v2.get(
        ids=[first_chunk["chunk_id"], second_chunk["chunk_id"]],
        include=["metadatas", "documents"],
    )
    meta_by_id = dict(zip(stored["ids"], stored["metadatas"], strict=True))

    first_meta = meta_by_id[first_chunk["chunk_id"]]
    second_meta = meta_by_id[second_chunk["chunk_id"]]
    assert first_meta["strategy"] == "recursive"
    assert first_meta["strategy_version"] == "v2"
    assert first_meta["split_fallback"] == "none"
    assert json.loads(first_meta["paragraph_ids"]) == first_chunk["paragraph_ids"]
    assert first_meta["paragraph_count"] == len(first_chunk["paragraph_ids"])
    assert json.loads(first_meta["source_pages"]) == first_chunk["source_pages"]
    assert json.loads(first_meta["paragraph_source_pages"]) == first_chunk["paragraph_source_pages"]
    assert "prev_chunk_id" not in first_meta  # None omitted for Chroma compatibility
    assert first_meta["next_chunk_id"] == second_chunk["chunk_id"]
    assert second_meta["prev_chunk_id"] == first_chunk["chunk_id"]

    # V1 metadata stays minimal without V2-only keys.
    v1_meta = build_chunk_metadata(v1_chunks[0])
    assert set(v1_meta.keys()) == {"document_name", "page_number", "start_char", "end_char"}

    # Identical query vector retrieves cleanly from either collection independently.
    query_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v1_matches = query_chunks(query_vec, top_k=2, persist_dir=chroma_dir)
    v2_matches = query_chunks(
        query_vec,
        top_k=2,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
    )
    assert v1_matches[0]["chunk_id"] in {c["chunk_id"] for c in v1_chunks}
    assert v2_matches[0]["chunk_id"] in {c["chunk_id"] for c in v2_chunks}
    assert v1_matches[0]["chunk_id"] != v2_matches[0]["chunk_id"]
    assert v2_matches[0]["metadata"]["strategy_version"] == "v2"


def test_versioned_embeddings_cache_reuse_and_cli_indexing_and_retrieval(
    tmp_path: Path,
) -> None:
    raw_pages = extract_pdf_text(SAMPLE_PDF)
    cleaned_pages = preprocess_pages(raw_pages).pages
    v2_chunks = chunk_pages_recursive(cleaned_pages, chunk_size=800, overlap=0)

    chunks_path = tmp_path / "chunks_v2.json"
    v2_embed_dir = tmp_path / "storage" / "v2"
    chroma_dir = tmp_path / "chroma_cli"
    write_json(chunks_path, v2_chunks, source=SAMPLE_PDF, overwrite=True)

    loaded_chunks, chunks_hash = load_chunks(chunks_path)
    chunk_ids = [c["chunk_id"] for c in loaded_chunks]
    vectors = _deterministic_vectors(loaded_chunks)
    save_embeddings(v2_embed_dir, chunks_path, vectors, chunk_ids, chunks_hash, overwrite=False)

    # 1. Verified cache reuse returns matrix with zero API tokens.
    cached, mismatch = try_load_cached_embeddings(v2_embed_dir, chunk_ids, chunks_hash)
    assert mismatch is None
    assert cached is not None and np.allclose(cached, vectors)

    with patch("app.indexing.embed_chunks_with_usage") as mock_embed:
        load_result = load_or_generate_embeddings_with_stats(loaded_chunks, chunks_hash, v2_embed_dir)
        assert not mock_embed.called
        assert load_result.reused_count == len(loaded_chunks)
        assert load_result.generated_count == 0
        assert load_result.api_tokens_used == 0

    # 2. Embeddings CLI reuses verified storage/v2/ cache without calling OpenAI.
    embed_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.embeddings",
            str(chunks_path),
            "--output-dir",
            str(v2_embed_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert embed_cli.returncode == 0, embed_cli.stderr
    assert f"Embeddings generated: 0 | reused: {len(loaded_chunks)}" in embed_cli.stdout
    assert "API token usage: 0" in embed_cli.stdout
    assert "Reused verified cached embeddings" in embed_cli.stdout

    # 3. Indexing CLI indexes into document_chunks_v2 reusing cached vectors and prints observability.
    index_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.indexing",
            str(chunks_path),
            "--embeddings-dir",
            str(v2_embed_dir),
            "--chroma-dir",
            str(chroma_dir),
            "--collection",
            COLLECTION_NAME_V2,
        ],
        capture_output=True,
        text=True,
    )
    assert index_cli.returncode == 0, index_cli.stderr
    assert f"Collection: {COLLECTION_NAME_V2} (distance: cosine)" in index_cli.stdout
    assert f"Embeddings generated: 0 | reused: {len(loaded_chunks)}" in index_cli.stdout
    assert "API token usage: 0" in index_cli.stdout
    assert f"Collection count: {len(loaded_chunks)}" in index_cli.stdout

    # 4. Retrieval CLI accepts --collection and fails cleanly when querying an empty default collection.
    empty_v1_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.retrieval",
            "What is the water boiling time?",
            "--chroma-dir",
            str(chroma_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert empty_v1_cli.returncode != 0
    assert "Collection 'document_chunks' is empty" in empty_v1_cli.stderr
