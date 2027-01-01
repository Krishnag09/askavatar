"""Offline unit tests for benchmark integration, retrieval runs, blind review, and scoring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app import askavatar_eval
from app.chunking import ChunkRecord, chunk_pages, chunk_pages_recursive
from app.contextualization import classify_content_type, contextualize_chunks
from app.evaluation import (
    BENCHMARK_MANIFEST_FILENAME,
    QUESTIONS_FILENAME,
    assemble_judged_rows,
    benchmark_questions_list,
    build_blind_review_dataset,
    export_frozen_benchmark,
    format_evaluation_report,
    generate_evaluation_report,
    load_jsonl,
    load_or_embed_queries,
    load_saved_query_embeddings,
    run_benchmark_retrieval,
    save_jsonl,
    save_query_embeddings,
    verify_direct_hit_consistency,
)
from app.indexing import index_chunks
from app.vector_store import (
    COLLECTION_NAME,
    COLLECTION_NAME_V2,
    COLLECTION_NAME_V3,
    NIST_COLLECTION_NAME_V1,
    NIST_COLLECTION_NAME_V2,
    NIST_COLLECTION_NAME_V3,
)


def _make_doc_pages(doc_name: str, count: int = 8) -> list[dict]:
    return [
        {
            "document_name": doc_name,
            "page_number": idx,
            "text": (
                f"{doc_name} section {idx} heading\n\n"
                f"{doc_name} page {idx} substantive body discussing concept {idx} in detail."
            ),
            "needs_inspection": False,
            "source_pages": [idx],
            "exact_duplicates": [],
            "removed_exact_duplicates": [],
            "near_duplicates": [],
        }
        for idx in range(1, count + 1)
    ]


def _seeded_vectors(n: int, dim: int = 8, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def test_askavatar_eval_builtin_checks_and_benchmark_freeze(tmp_path: Path) -> None:
    # Regression guard: upstream askavatar_eval self-test must always pass.
    askavatar_eval.test()
    assert askavatar_eval.BENCHMARK_VERSION == "v1.1"
    assert len(askavatar_eval.GOLD) == 60
    assert "TCP port" in askavatar_eval.GOLD["nist-28"]["question"]
    assert askavatar_eval.GOLD["nist-28"]["evidence"] == {}

    # Single-line dotted-leader TOC tail (like NIST PDF page 4) classifies as table_of_contents.
    toc_tail: ChunkRecord = {
        "chunk_id": "toc-tail",
        "document_name": "NIST.CSWP.29.pdf",
        "page_number": 4,
        "text": "Cybersecurity and privacy risk relationship ................................................ 13",
        "start_char": 0,
        "end_char": 95,
    }
    assert classify_content_type(toc_tail) == "table_of_contents"

    eval_dir = tmp_path / "eval"
    q_path, m_path, digest = export_frozen_benchmark(eval_dir, overwrite=False)
    assert q_path == eval_dir / QUESTIONS_FILENAME
    assert m_path == eval_dir / BENCHMARK_MANIFEST_FILENAME
    assert len(load_jsonl(q_path)) == 60

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["benchmark_version"] == "v1.1"
    assert manifest["question_count"] == 60
    assert manifest["questions_sha256"] == digest
    assert manifest["exclude_front_matter"] is False
    assert "manual-17" in manifest["ground_truth_rubric"]["question_notes"]
    assert "nist-28" in manifest["ground_truth_rubric"]["question_notes"]


def test_shared_query_embedding_cache_and_tamper_detection(tmp_path: Path) -> None:
    questions = benchmark_questions_list()
    matrix = _seeded_vectors(len(questions), dim=8, seed=11)
    eval_dir = tmp_path / "eval_cache"

    saved = save_query_embeddings(eval_dir, questions, matrix, overwrite=False)
    assert np.allclose(saved, matrix)

    # Cached vectors are reused without any OpenAI call.
    with patch("app.evaluation.api_client") as mock_client:
        reused, tokens, generated, reused_count = load_or_embed_queries(questions, eval_dir)
        assert not mock_client.called
        assert tokens == 0
        assert generated == 0
        assert reused_count == 60
        assert np.allclose(reused, matrix)

    # Modifying a question invalidates the cached query embeddings.
    altered = [dict(q) for q in questions]
    altered[0]["question"] = "Modified question text?"
    with pytest.raises(ValueError, match="questions_digest"):
        load_saved_query_embeddings(eval_dir, altered)


def test_full_300_run_offline_benchmark_blind_sheet_and_scoring(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_eval"
    eval_dir = tmp_path / "eval_out"

    def fake_ctx_gen(model: str, system_prompt: str, user_message: str, chunk_id: str):
        return f"Contextual description for {chunk_id[:8]}.", 80, 25

    # Build isolated V1, V2, V3 collections for both manual and nist.
    for doc_name, col_v1, col_v2, col_v3, seed in [
        ("manual.pdf", COLLECTION_NAME, COLLECTION_NAME_V2, COLLECTION_NAME_V3, 1),
        ("nist.pdf", NIST_COLLECTION_NAME_V1, NIST_COLLECTION_NAME_V2, NIST_COLLECTION_NAME_V3, 2),
    ]:
        pages = _make_doc_pages(doc_name, count=8)
        v1_chunks = chunk_pages(pages, chunk_size=800, overlap=150)
        v2_chunks = chunk_pages_recursive(pages, chunk_size=800, overlap=0)
        v3_chunks, _ = contextualize_chunks(v2_chunks, generator=fake_ctx_gen)

        index_chunks(v1_chunks, _seeded_vectors(len(v1_chunks), dim=8, seed=seed * 10 + 1), persist_dir=chroma_dir, collection_name=col_v1)
        index_chunks(v2_chunks, _seeded_vectors(len(v2_chunks), dim=8, seed=seed * 10 + 2), persist_dir=chroma_dir, collection_name=col_v2)
        index_chunks(v3_chunks, _seeded_vectors(len(v3_chunks), dim=8, seed=seed * 10 + 3), persist_dir=chroma_dir, collection_name=col_v3)

    questions = benchmark_questions_list()
    query_matrix = _seeded_vectors(len(questions), dim=8, seed=99)

    raw_runs = run_benchmark_retrieval(
        questions,
        query_matrix,
        persist_dir=chroma_dir,
        top_k=5,
        max_context_tokens=3000,
        exclude_front_matter=False,
    )

    assert len(raw_runs) == 300
    assert all(0 <= run["context_tokens"] <= 3000 for run in raw_runs)
    assert all(len(run["hits"]) == 5 for run in raw_runs)
    assert all("Contextual description for" not in c["text"] for run in raw_runs for c in run["context_chunks"])

    # Direct-hit consistency check passes on valid runs and rejects mismatched hits.
    verify_direct_hit_consistency(raw_runs)
    tampered = [dict(r) for r in raw_runs]
    v2_idx = next(i for i, r in enumerate(tampered) if r["id"] == "manual-01" and r["config"] == "v2+1")
    tampered[v2_idx] = dict(tampered[v2_idx], hits=list(reversed(tampered[v2_idx]["hits"])))
    with pytest.raises(ValueError, match="Direct-hit inconsistency"):
        verify_direct_hit_consistency(tampered)

    # Persist raw runs before blind sheet construction.
    raw_path = eval_dir / "raw_retrieval.jsonl"
    save_jsonl(raw_path, raw_runs, overwrite=False)
    reloaded_runs = load_jsonl(raw_path)
    assert len(reloaded_runs) == 300

    # Build configuration-blind review dataset.
    blind = build_blind_review_dataset(reloaded_runs, questions, seed=42)
    assert blind["summary"]["total_questions"] == 60
    assert blind["summary"]["total_runs"] == 300
    assert blind["summary"]["total_unique_judgments"] > 0

    # Verify strict blindness: no config names, ranks, distances, or summaries leak into candidates.
    forbidden_keys = {"config", "collection_name", "distance", "rank", "retrieval_rank", "contextual_summary"}
    for q in blind["questions"]:
        for cand in q["candidates"]:
            assert not (forbidden_keys & set(cand.keys()))
            assert cand["supported_labels"] == []
            assert "Contextual description for" not in cand["text"]

    # Simulate human annotation (mark first candidate of each positive question as supporting all labels)
    # and verify assembly + official askavatar_eval.score + report formatting.
    annotated = json.loads(json.dumps(blind))
    for q in annotated["questions"]:
        if q["evidence"] and q["candidates"]:
            q["candidates"][0]["supported_labels"] = sorted(q["evidence"].keys())

    judged_rows = assemble_judged_rows(reloaded_runs, annotated)
    assert len(judged_rows) == 300

    report = generate_evaluation_report(judged_rows)
    assert len(report) == 10  # 2 documents x 5 configs
    formatted = format_evaluation_report(report)
    assert "Document: manual" in formatted
    assert "Document: nist" in formatted
    assert "Recall@5" in formatted
    assert "MRR@5" in formatted
