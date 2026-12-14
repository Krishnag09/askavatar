"""Offline tests for embedding verification, ChromaDB indexing, persistence, and retrieval."""

import json
from pathlib import Path
from unittest.mock import patch

import chromadb
import numpy as np
import pytest

from app.chunking import ChunkRecord, chunk_pages
from app.cli import write_json
from app.embeddings import MANIFEST_NAME, MATRIX_NAME, load_chunks, load_saved, save_embeddings
from app.indexing import index_chunks, load_or_generate_embeddings
from app.ingestion import extract_pdf_text
from app.retrieval import query_chunks, retrieve_chunks
from app.vector_store import (
    COLLECTION_NAME,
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
