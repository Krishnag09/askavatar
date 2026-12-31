"""Automated multi-configuration retrieval benchmark and blind-evaluation harness.

Integrates ``app/askavatar_eval.py`` with AskAvatar's V1, V2, and V3 pipelines
across two independent corpora (Recovery Manual and NIST CSF 2.0):

1. ``export-benchmark`` — Freezes and versions the 60 validated questions and
   ground-truth rubric into ``storage/eval/``.
2. ``embed-queries`` — Embeds all 60 questions once with ``text-embedding-3-small``
   and caches verified float32 vectors so every configuration uses identical queries.
3. ``run`` — Executes all 300 retrieval runs (60 questions x 5 configs:
   ``v1``, ``v2``, ``v2+1``, ``v3``, ``v3+1``) with ``top_k=5`` and a shared
   3000-token context cap, verifies identical direct hits between non-expanded
   and expanded configs, and persists raw retrieval traces before any judgment.
4. ``prepare-blind`` — Deduplicates retrieved chunks per question, strips all
   configuration identifiers and generated summaries, shuffles deterministically,
   and writes a configuration-blind review dataset for human annotation.
5. ``assemble`` / ``report`` — Maps completed blind judgments back to all 300 runs,
   delegates metric calculation to ``app.askavatar_eval.score``, and renders
   per-document / per-configuration tables.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from openai import APIError

from app.askavatar_eval import BENCHMARK_VERSION, CONFIGS, GOLD, score as score_eval_rows
from app.cli import write_json
from app.embeddings import (
    MODEL_NAME,
    api_client,
    count_tokens,
    format_openai_error,
    request_embeddings_with_usage,
    validate_matrix,
)
from app.retrieval import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    _get_token_encoder,
    estimate_context_tokens,
    query_chunks,
    query_chunks_with_expansion,
)
from app.vector_store import (
    COLLECTION_NAME,
    COLLECTION_NAME_V2,
    COLLECTION_NAME_V3,
    DEFAULT_CHROMA_DIR,
    NIST_COLLECTION_NAME_V1,
    NIST_COLLECTION_NAME_V2,
    NIST_COLLECTION_NAME_V3,
    resolve_chroma_dir,
)

DEFAULT_EVAL_DIR = Path("storage/eval")
DEFAULT_TOP_K = 5
DEFAULT_BLIND_SEED = 42

QUESTIONS_FILENAME = "questions.jsonl"
BENCHMARK_MANIFEST_FILENAME = "benchmark_manifest.json"
QUERY_MATRIX_FILENAME = "query_embeddings.npy"
QUERY_MANIFEST_FILENAME = "query_embeddings_manifest.json"
RAW_RETRIEVAL_FILENAME = "raw_retrieval.jsonl"
BLIND_REVIEW_FILENAME = "blind_review_dataset.json"
JUDGED_FILENAME = "judged.jsonl"
REPORT_FILENAME = "report.json"

# Isolated collection registry per document so Manual V1/V2/V3 and NIST V1/V2/V3
# never collide inside the shared persistent ChromaDB directory.
DOCUMENT_COLLECTIONS: dict[str, dict[str, str]] = {
    "manual": {
        "v1": COLLECTION_NAME,
        "v2": COLLECTION_NAME_V2,
        "v2+1": COLLECTION_NAME_V2,
        "v3": COLLECTION_NAME_V3,
        "v3+1": COLLECTION_NAME_V3,
    },
    "nist": {
        "v1": NIST_COLLECTION_NAME_V1,
        "v2": NIST_COLLECTION_NAME_V2,
        "v2+1": NIST_COLLECTION_NAME_V2,
        "v3": NIST_COLLECTION_NAME_V3,
        "v3+1": NIST_COLLECTION_NAME_V3,
    },
}

CONFIG_EXPANSION_DEPTH: dict[str, int] = {
    "v1": 0,
    "v2": 0,
    "v2+1": 1,
    "v3": 0,
    "v3+1": 1,
}

# Frozen ground-truth validation notes documented prior to running the benchmark.
GROUND_TRUTH_RUBRIC: dict[str, Any] = {
    "benchmark_version": BENCHMARK_VERSION,
    "general_rules": [
        "Judge strictly from original source text, blind to retrieval configuration.",
        "Award no credit for pure Table of Contents or standalone heading matches.",
        "Accept equivalent passages that substantiate the exact evidence claim.",
        "Negative questions (empty evidence) receive [] for all hits and context.",
    ],
    "nist_section_to_pdf_page_map": {
        "§1": "PDF pages 6-7 (doc pages 1-2)",
        "§2": "PDF pages 8-10 (doc pages 3-5)",
        "§3.1": "PDF pages 11-12 (doc pages 6-7)",
        "§3.2": "PDF pages 12-13 (doc pages 7-8)",
        "§4": "PDF page 14 (doc page 9)",
        "Appendix A": "PDF pages 20-28 (doc pages 15-23)",
        "Appendix B": "PDF pages 29-30 (doc pages 24-25)",
        "Appendix C (Glossary)": "PDF pages 31-32 (doc pages 26-27)",
    },
    "question_notes": {
        "manual-17": (
            "Equivalent passage: identical bullet list ('You cannot work this Step perfectly. "
            "You work it daily. It gets easier with time.') appears on both PDF page 148 (Step 6) "
            "and PDF page 160 (Step 7). Accept page 160 as equivalent in V1; V2/V3 deduplicates "
            "page 160 into canonical page 148 with source_pages=[148, 160]."
        ),
        "manual-18": (
            "Both evidence claims reside on PDF page 66, split across two adjacent V2/V3 chunks "
            "(offsets [0:649] and [651:1360])."
        ),
        "nist-equivalent-passages": (
            "Concise complete definitions in §1 Overview (PDF p6), Preface (PDF p5), "
            "Appendix A Table 1 (PDF p20), Appendix B Table 2 (PDF p29-30), or Appendix C Glossary "
            "(PDF p31) count as equivalent passages when they substantiate the evidence label."
        ),
        "nist-28": (
            "Replaced prior CAD licensing fee question with unambiguously out-of-scope "
            "'What is the mandatory TCP port number required for CSF 2.0 telemetry?' "
            "(verified zero occurrences in NIST.CSWP.29.pdf)."
        ),
    },
}


# ---------------------------------------------------------------------------
# 1. Benchmark Export and Versioning
# ---------------------------------------------------------------------------


def benchmark_questions_list(docs: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Return ordered benchmark questions from ``app.askavatar_eval.GOLD``."""
    allowed = set(docs) if docs is not None else None
    return [
        dict(item)
        for item in GOLD.values()
        if allowed is None or item["doc"] in allowed
    ]


def compute_questions_digest(questions: Sequence[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hash over ordered question IDs, text, and evidence."""
    canonical = json.dumps(
        [
            [q["id"], q["doc"], q["category"], q["question"], q["evidence"]]
            for q in questions
        ],
        ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def export_frozen_benchmark(
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path, str]:
    """Export and freeze the 60 validated questions and rubric manifest under ``output_dir``."""
    resolved_dir = output_dir.expanduser()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    questions = benchmark_questions_list()
    questions_path = resolved_dir / QUESTIONS_FILENAME
    manifest_path = resolved_dir / BENCHMARK_MANIFEST_FILENAME

    if not overwrite:
        for path in (questions_path, manifest_path):
            if path.exists():
                raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")

    jsonl_payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in questions) + "\n"
    questions_path.write_text(jsonl_payload, encoding="utf-8")
    questions_sha256 = sha256(jsonl_payload.encode("utf-8")).hexdigest()

    manifest = {
        "benchmark_version": BENCHMARK_VERSION,
        "frozen_at": datetime.now(UTC).isoformat(),
        "question_count": len(questions),
        "documents": sorted({q["doc"] for q in questions}),
        "configs": list(CONFIGS),
        "top_k": DEFAULT_TOP_K,
        "max_context_tokens": DEFAULT_MAX_CONTEXT_TOKENS,
        "exclude_front_matter": False,
        "questions_file": QUESTIONS_FILENAME,
        "questions_sha256": questions_sha256,
        "semantic_digest": compute_questions_digest(questions),
        "ground_truth_rubric": GROUND_TRUTH_RUBRIC,
    }
    write_json(manifest_path, manifest, source=questions_path, overwrite=overwrite)
    return questions_path, manifest_path, questions_sha256


# ---------------------------------------------------------------------------
# 2. Shared Query Embedding Cache
# ---------------------------------------------------------------------------


def load_saved_query_embeddings(
    eval_dir: Path,
    questions: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Load and verify cached query embeddings matching exact question IDs and text."""
    manifest_path = eval_dir / QUERY_MANIFEST_FILENAME
    matrix_path = eval_dir / QUERY_MATRIX_FILENAME
    with manifest_path.open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a JSON object in query embeddings manifest")
    if manifest.get("model") != MODEL_NAME:
        raise ValueError(f"Query manifest model {manifest.get('model')!r} != {MODEL_NAME!r}")
    expected_ids = [q["id"] for q in questions]
    expected_digest = compute_questions_digest(questions)
    if manifest.get("question_ids") != expected_ids:
        raise ValueError("Query manifest question_ids do not match current benchmark questions")
    if manifest.get("questions_digest") != expected_digest:
        raise ValueError("Query manifest questions_digest does not match current benchmark questions")
    dimension = manifest.get("embedding_dimension")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("Query manifest embedding_dimension must be a positive integer")

    with matrix_path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != manifest.get("embeddings_sha256"):
            raise ValueError("Query embeddings matrix SHA-256 mismatch")
        source.seek(0)
        matrix = np.load(source, allow_pickle=False)
    validate_matrix(matrix, len(questions), dimension)
    return matrix


def save_query_embeddings(
    eval_dir: Path,
    questions: Sequence[dict[str, Any]],
    matrix: np.ndarray,
    *,
    overwrite: bool = False,
) -> np.ndarray:
    """Atomically save shared benchmark query embeddings and their verification manifest."""
    resolved_dir = eval_dir.expanduser()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    validate_matrix(matrix, len(questions), matrix.shape[1] if matrix.ndim == 2 else 0)

    matrix_target = resolved_dir / QUERY_MATRIX_FILENAME
    manifest_target = resolved_dir / QUERY_MANIFEST_FILENAME
    if not overwrite and (matrix_target.exists() or manifest_target.exists()):
        raise FileExistsError(
            f"Query embeddings already exist in {resolved_dir}. Use --overwrite to replace."
        )

    with TemporaryDirectory(prefix=".query-emb-", dir=resolved_dir) as temp_dir:
        staging = Path(temp_dir)
        staged_matrix = staging / QUERY_MATRIX_FILENAME
        np.save(staged_matrix, matrix.astype(np.float32, copy=False), allow_pickle=False)
        with staged_matrix.open("rb") as handle:
            matrix_hash = file_digest(handle, "sha256").hexdigest()

        manifest = {
            "benchmark_version": BENCHMARK_VERSION,
            "model": MODEL_NAME,
            "embedding_dimension": int(matrix.shape[1]),
            "question_count": len(questions),
            "question_ids": [q["id"] for q in questions],
            "questions_digest": compute_questions_digest(questions),
            "embeddings_sha256": matrix_hash,
            "created_at": datetime.now(UTC).isoformat(),
        }
        staged_manifest = staging / QUERY_MANIFEST_FILENAME
        staged_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        staged_matrix.replace(matrix_target)
        staged_manifest.replace(manifest_target)

    return load_saved_query_embeddings(resolved_dir, questions)


def load_or_embed_queries(
    questions: Sequence[dict[str, Any]],
    eval_dir: Path,
    *,
    overwrite: bool = False,
) -> tuple[np.ndarray, int, int, int]:
    """Reuse verified cached query vectors or embed all benchmark questions once.

    Returns ``(matrix, api_tokens_used, generated_count, reused_count)``.
    """
    resolved_dir = eval_dir.expanduser()
    matrix_path = resolved_dir / QUERY_MATRIX_FILENAME
    manifest_path = resolved_dir / QUERY_MANIFEST_FILENAME

    if not overwrite and matrix_path.is_file() and manifest_path.is_file():
        matrix = load_saved_query_embeddings(resolved_dir, questions)
        return matrix, 0, 0, len(questions)

    count_tokens([(q["id"], q["question"]) for q in questions])
    with api_client() as client:
        matrix, tokens_used = request_embeddings_with_usage(
            client, [q["question"] for q in questions]
        )
    saved = save_query_embeddings(resolved_dir, questions, matrix, overwrite=overwrite)
    return saved, tokens_used, len(questions), 0


# ---------------------------------------------------------------------------
# 3. Automated Retrieval Execution & Consistency Verification
# ---------------------------------------------------------------------------


def _parse_source_pages(metadata: dict[str, Any]) -> list[int]:
    """Decode Chroma-serialized ``source_pages`` metadata or fall back to ``[page_number]``."""
    raw = metadata.get("source_pages")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and all(type(p) is int for p in parsed):
                return parsed
        except json.JSONDecodeError:
            pass
    page = metadata.get("page_number")
    return [page] if type(page) is int else []


def run_single_retrieval(
    question_record: dict[str, Any],
    query_vector: np.ndarray,
    *,
    config: str,
    collection_name: str,
    persist_dir: Path | str | None = None,
    top_k: int = DEFAULT_TOP_K,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    exclude_front_matter: bool = False,
) -> dict[str, Any]:
    """Execute one benchmark retrieval run and record full unjudged retrieval trace.

    Measures latency strictly around retrieval + optional context window expansion
    (neighbor expansion), excluding query embedding and grading per ``askavatar_eval.py``.
    Enforces the shared ``max_context_tokens`` cap across all configurations.
    """
    if config not in CONFIG_EXPANSION_DEPTH:
        raise ValueError(f"Unsupported evaluation config {config!r}")

    expand_depth = CONFIG_EXPANSION_DEPTH[config]
    encoder = _get_token_encoder()

    started = perf_counter()
    if expand_depth > 0:
        expanded = query_chunks_with_expansion(
            query_vector,
            top_k=top_k,
            persist_dir=persist_dir,
            collection_name=collection_name,
            expand_neighbors=expand_depth,
            max_context_tokens=max_context_tokens,
            exclude_front_matter=exclude_front_matter,
        )
        elapsed_ms = (perf_counter() - started) * 1000.0
        direct_matches = expanded["direct_matches"]
        context_chunks = [
            {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "page_number": chunk["metadata"].get("page_number"),
                "source_pages": _parse_source_pages(chunk["metadata"]),
                "content_type": chunk["metadata"].get("content_type"),
                "is_direct_match": chunk["is_direct_match"],
                "retrieval_rank": chunk["retrieval_rank"],
                "distance": chunk["distance"],
                "hop_distance": chunk["hop_distance"],
                "token_count": chunk["token_count"],
                "window_index": chunk["window_index"],
            }
            for window in expanded["windows"]
            for chunk in window["chunks"]
        ]
        context_tokens = expanded["total_tokens"]
    else:
        direct_matches = query_chunks(
            query_vector,
            top_k=top_k,
            persist_dir=persist_dir,
            collection_name=collection_name,
            exclude_front_matter=exclude_front_matter,
        )
        elapsed_ms = (perf_counter() - started) * 1000.0

        # Apply the same shared 3000-token context cap in rank order for fair comparison.
        context_chunks = []
        context_tokens = 0
        for rank, match in enumerate(direct_matches, start=1):
            tok = estimate_context_tokens(match["text"], encoder)
            if context_tokens + tok > max_context_tokens:
                continue
            context_tokens += tok
            context_chunks.append(
                {
                    "chunk_id": match["chunk_id"],
                    "text": match["text"],
                    "page_number": match["metadata"].get("page_number"),
                    "source_pages": _parse_source_pages(match["metadata"]),
                    "content_type": match["metadata"].get("content_type"),
                    "is_direct_match": True,
                    "retrieval_rank": rank,
                    "distance": match["distance"],
                    "hop_distance": 0,
                    "token_count": tok,
                    "window_index": rank,
                }
            )

    hits = [
        {
            "rank": rank,
            "chunk_id": match["chunk_id"],
            "text": match["text"],
            "page_number": match["metadata"].get("page_number"),
            "source_pages": _parse_source_pages(match["metadata"]),
            "content_type": match["metadata"].get("content_type"),
            "distance": match["distance"],
        }
        for rank, match in enumerate(direct_matches, start=1)
    ]

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "id": question_record["id"],
        "doc": question_record["doc"],
        "category": question_record["category"],
        "question": question_record["question"],
        "config": config,
        "collection_name": collection_name,
        "expand_neighbors": expand_depth,
        "exclude_front_matter": exclude_front_matter,
        "top_k": top_k,
        "max_context_tokens": max_context_tokens,
        "hits": hits,
        "context_chunks": context_chunks,
        "context_tokens": context_tokens,
        "ms": round(elapsed_ms, 3),
    }


def verify_direct_hit_consistency(raw_runs: Sequence[dict[str, Any]]) -> None:
    """Assert identical top-K direct-hit chunk IDs and rankings for v2/v2+1 and v3/v3+1."""
    by_key: dict[tuple[str, str], list[str]] = {}
    question_ids: set[str] = set()
    for run in raw_runs:
        key = (run["id"], run["config"])
        if key in by_key:
            raise ValueError(f"Duplicate raw retrieval run for {key}")
        by_key[key] = [hit["chunk_id"] for hit in run["hits"]]
        question_ids.add(run["id"])

    for qid in sorted(question_ids):
        for base_cfg in ("v2", "v3"):
            exp_cfg = f"{base_cfg}+1"
            if (qid, base_cfg) in by_key and (qid, exp_cfg) in by_key:
                base_ids = by_key[(qid, base_cfg)]
                exp_ids = by_key[(qid, exp_cfg)]
                if base_ids != exp_ids:
                    raise ValueError(
                        f"Direct-hit inconsistency for {qid}: "
                        f"{base_cfg}={base_ids} != {exp_cfg}={exp_ids}"
                    )


def run_benchmark_retrieval(
    questions: Sequence[dict[str, Any]],
    query_embeddings: np.ndarray,
    *,
    persist_dir: Path | str | None = None,
    configs: Sequence[str] = CONFIGS,
    collections_by_doc: dict[str, dict[str, str]] = DOCUMENT_COLLECTIONS,
    top_k: int = DEFAULT_TOP_K,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    exclude_front_matter: bool = False,
) -> list[dict[str, Any]]:
    """Run all configured retrieval variants across all questions with shared query vectors."""
    validate_matrix(query_embeddings, len(questions), query_embeddings.shape[1] if query_embeddings.ndim == 2 else 0)
    raw_runs: list[dict[str, Any]] = []

    for question_record, query_vec in zip(questions, query_embeddings, strict=True):
        doc = question_record["doc"]
        doc_collections = collections_by_doc[doc]
        for config in configs:
            run = run_single_retrieval(
                question_record,
                query_vec,
                config=config,
                collection_name=doc_collections[config],
                persist_dir=persist_dir,
                top_k=top_k,
                max_context_tokens=max_context_tokens,
                exclude_front_matter=exclude_front_matter,
            )
            raw_runs.append(run)

    verify_direct_hit_consistency(raw_runs)
    return raw_runs


def save_jsonl(path: Path, records: Sequence[dict[str, Any]], *, overwrite: bool = False) -> None:
    """Write a sequence of JSON objects as newline-delimited JSON."""
    resolved = path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"{resolved} already exists. Use --overwrite to replace it.")
    payload = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    resolved.write_text(payload, encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records from ``path``."""
    resolved = path.expanduser()
    lines = [line for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


# ---------------------------------------------------------------------------
# 4. Configuration-Blind Review Dataset & Judgment Assembly
# ---------------------------------------------------------------------------


def build_blind_review_dataset(
    raw_runs: Sequence[dict[str, Any]],
    questions: Sequence[dict[str, Any]],
    *,
    seed: int = DEFAULT_BLIND_SEED,
) -> dict[str, Any]:
    """Deduplicate retrieved chunks per question into a configuration-blind review sheet.

    Design guarantees:
    - Each unique ``(question_id, chunk_id)`` across all direct hits and expanded
      neighbors is judged exactly once.
    - Strips ALL configuration names, collection names, retrieval ranks, distances,
      and generated contextual summaries—showing only original source text.
    - Deterministically shuffles candidate order per question to eliminate position bias.
    - Leaves ``supported_labels`` empty (``[]``) for manual human grading.
    """
    questions_by_id = {q["id"]: q for q in questions}
    candidates_by_q: dict[str, dict[str, dict[str, Any]]] = {q["id"]: {} for q in questions}

    for run in raw_runs:
        qid = run["id"]
        bucket = candidates_by_q.setdefault(qid, {})
        for entry in [*run["hits"], *run["context_chunks"]]:
            cid = entry["chunk_id"]
            if cid not in bucket:
                bucket[cid] = {
                    "chunk_id": cid,
                    "page_number": entry.get("page_number"),
                    "source_pages": entry.get("source_pages", []),
                    "text": entry["text"],
                }

    review_questions: list[dict[str, Any]] = []
    review_counter = 1
    judgments_by_doc: dict[str, int] = {}

    for q in questions:
        qid = q["id"]
        unique_items = list(candidates_by_q.get(qid, {}).values())
        # Deterministic per-question shuffle independent of which config ran first.
        rng = random.Random(f"{seed}:{qid}")
        unique_items.sort(key=lambda item: item["chunk_id"])
        rng.shuffle(unique_items)

        blind_candidates: list[dict[str, Any]] = []
        for item in unique_items:
            blind_candidates.append(
                {
                    "review_id": f"blind-{review_counter:04d}",
                    "chunk_id": item["chunk_id"],
                    "page_number": item["page_number"],
                    "source_pages": item["source_pages"],
                    "text": item["text"],
                    "supported_labels": [],
                }
            )
            review_counter += 1

        doc = q["doc"]
        judgments_by_doc[doc] = judgments_by_doc.get(doc, 0) + len(blind_candidates)
        rubric_note = GROUND_TRUTH_RUBRIC["question_notes"].get(qid)
        review_questions.append(
            {
                "id": qid,
                "doc": doc,
                "category": q["category"],
                "question": q["question"],
                "evidence": q["evidence"],
                "rubric_note": rubric_note,
                "candidate_count": len(blind_candidates),
                "candidates": blind_candidates,
            }
        )

    total_unique = review_counter - 1
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "blind_seed": seed,
        "instructions": (
            "For each candidate chunk, add the evidence label keys (e.g. ['a'] or ['a', 'b']) "
            "that are substantively supported by the ORIGINAL chunk text alone. Leave [] for "
            "irrelevant, heading-only, or TOC matches. Configurations, ranks, and summaries are hidden."
        ),
        "ground_truth_rubric": GROUND_TRUTH_RUBRIC,
        "summary": {
            "total_questions": len(review_questions),
            "total_runs": len(raw_runs),
            "total_unique_judgments": total_unique,
            "unique_judgments_by_doc": judgments_by_doc,
            "positive_question_judgments": sum(
                q["candidate_count"] for q in review_questions if q["evidence"]
            ),
            "negative_question_judgments": sum(
                q["candidate_count"] for q in review_questions if not q["evidence"]
            ),
        },
        "questions": review_questions,
    }


def assemble_judged_rows(
    raw_runs: Sequence[dict[str, Any]],
    blind_dataset: dict[str, Any],
) -> list[dict[str, Any]]:
    """Map completed blind chunk judgments back onto all raw runs for ``askavatar_eval.score``.

    Because every ``(question_id, chunk_id)`` pair is judged once, ``v2``/``v2+1`` and
    ``v3``/``v3+1`` are guaranteed identical direct-hit judgments whenever their raw
    retrieval runs match.
    """
    judgments_by_pair: dict[tuple[str, str], list[str]] = {}
    for q in blind_dataset["questions"]:
        qid = q["id"]
        valid_labels = set(q["evidence"].keys())
        for candidate in q["candidates"]:
            labels = candidate.get("supported_labels", [])
            if not isinstance(labels, list) or not all(isinstance(lbl, str) for lbl in labels):
                raise ValueError(f"Invalid supported_labels for {qid} / {candidate['chunk_id']}")
            invalid = set(labels) - valid_labels
            if invalid:
                raise ValueError(
                    f"Unsupported evidence labels {sorted(invalid)} for {qid} "
                    f"(valid: {sorted(valid_labels)})"
                )
            judgments_by_pair[(qid, candidate["chunk_id"])] = sorted(set(labels))

    judged_rows: list[dict[str, Any]] = []
    for run in raw_runs:
        qid = run["id"]
        hits_labels: list[list[str]] = []
        for hit in run["hits"][:DEFAULT_TOP_K]:
            key = (qid, hit["chunk_id"])
            if key not in judgments_by_pair:
                raise ValueError(f"Missing blind judgment for direct hit {key}")
            hits_labels.append(list(judgments_by_pair[key]))
        while len(hits_labels) < DEFAULT_TOP_K:
            hits_labels.append([])

        context_label_set: set[str] = set()
        for ctx_chunk in run["context_chunks"]:
            key = (qid, ctx_chunk["chunk_id"])
            if key not in judgments_by_pair:
                raise ValueError(f"Missing blind judgment for context chunk {key}")
            context_label_set.update(judgments_by_pair[key])

        judged_rows.append(
            {
                "id": qid,
                "config": run["config"],
                "hits": hits_labels,
                "context": sorted(context_label_set),
                "tokens": run["context_tokens"],
                "ms": run["ms"],
            }
        )

    return judged_rows


# ---------------------------------------------------------------------------
# 5. Scoring and Formatted Reporting
# ---------------------------------------------------------------------------


def generate_evaluation_report(judged_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute official benchmark metrics by delegating directly to ``askavatar_eval.score``."""
    return score_eval_rows(judged_rows)


def format_evaluation_report(report: dict[str, Any]) -> str:
    """Format per-document and per-configuration benchmark tables for console inspection."""
    lines = [f"=== AskAvatar Retrieval Benchmark Report ({BENCHMARK_VERSION}) ==="]
    docs = sorted({key.split("/")[0] for key in report})

    for doc in docs:
        lines.extend(
            [
                "",
                f"--- Document: {doc} ---",
                (
                    f"{'Config':<8} {'Recall@5':>9} {'Prec@5':>8} {'MRR@5':>8} "
                    f"{'Coverage':>9} {'Complete':>9} {'Tokens':>8} {'Latency(ms)':>12}"
                ),
                f"{'-' * 8} {'-' * 9} {'-' * 8} {'-' * 8} {'-' * 9} {'-' * 9} {'-' * 8} {'-' * 12}",
            ]
        )
        for cfg in CONFIGS:
            key = f"{doc}/{cfg}"
            if key not in report:
                continue
            ov = report[key]["overall"]
            lines.append(
                f"{cfg:<8} "
                f"{ov.get('recall5', 0.0):>9.4f} "
                f"{ov.get('precision5', 0.0):>8.4f} "
                f"{ov.get('rr5', 0.0):>8.4f} "
                f"{ov.get('coverage', 0.0):>9.4f} "
                f"{ov.get('complete', 0.0):>9.4f} "
                f"{ov.get('tokens', 0.0):>8.1f} "
                f"{ov.get('ms', 0.0):>12.2f}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI Orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with explicit subcommands separating retrieval from grading."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_export = subparsers.add_parser(
        "export-benchmark",
        help="Freeze and version the 60 validated questions and rubric manifest",
    )
    p_export.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_export.add_argument("--overwrite", action="store_true")

    p_embed = subparsers.add_parser(
        "embed-queries",
        help="Generate or reuse verified shared embeddings for all 60 benchmark questions",
    )
    p_embed.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_embed.add_argument("--overwrite", action="store_true")

    p_run = subparsers.add_parser(
        "run",
        help="Execute all 300 retrieval runs across v1, v2, v2+1, v3, v3+1 and persist raw traces",
    )
    p_run.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_run.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    p_run.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_run.add_argument("--max-context-tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    p_run.add_argument("--exclude-front-matter", action="store_true")
    p_run.add_argument("--overwrite", action="store_true")

    p_blind = subparsers.add_parser(
        "prepare-blind",
        help="Generate configuration-blind shuffled chunk review dataset from raw_retrieval.jsonl",
    )
    p_blind.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_blind.add_argument("--seed", type=int, default=DEFAULT_BLIND_SEED)
    p_blind.add_argument("--overwrite", action="store_true")

    p_report = subparsers.add_parser(
        "report",
        help="Assemble judged.jsonl from completed blind review and score via askavatar_eval.py",
    )
    p_report.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_report.add_argument("--blind-file", type=Path, default=None)
    p_report.add_argument("--overwrite", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate benchmark export, shared query embedding, retrieval, blind prep, and scoring."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    eval_dir = args.eval_dir.expanduser()

    try:
        if args.command == "export-benchmark":
            q_path, m_path, digest = export_frozen_benchmark(eval_dir, overwrite=args.overwrite)
            print(f"Exported frozen benchmark ({BENCHMARK_VERSION}) to {q_path}")
            print(f"Manifest: {m_path} | SHA-256: {digest}")
            return

        if args.command == "embed-queries":
            started = perf_counter()
            questions = benchmark_questions_list()
            matrix, tokens_used, generated, reused = load_or_embed_queries(
                questions, eval_dir, overwrite=args.overwrite
            )
            print(f"Query count: {len(questions)} | Matrix shape: {matrix.shape}")
            print(f"Generated: {generated} | Reused: {reused} | API tokens: {tokens_used:,}")
            print(f"Duration: {perf_counter() - started:.2f}s")
            return

        if args.command == "run":
            started = perf_counter()
            questions = benchmark_questions_list()
            query_matrix, tokens_used, generated, reused = load_or_embed_queries(
                questions, eval_dir, overwrite=False
            )
            chroma_dir = resolve_chroma_dir(args.chroma_dir)
            raw_runs = run_benchmark_retrieval(
                questions,
                query_matrix,
                persist_dir=chroma_dir,
                top_k=args.top_k,
                max_context_tokens=args.max_context_tokens,
                exclude_front_matter=args.exclude_front_matter,
            )
            raw_path = eval_dir / RAW_RETRIEVAL_FILENAME
            save_jsonl(raw_path, raw_runs, overwrite=args.overwrite)
            print(f"Saved {len(raw_runs)} raw retrieval runs to {raw_path}")
            print(
                f"Query embeddings: generated={generated}, reused={reused}, api_tokens={tokens_used:,} | "
                f"exclude_front_matter={args.exclude_front_matter} | "
                f"direct-hit consistency verified (v2==v2+1, v3==v3+1)"
            )
            print(f"Total duration: {perf_counter() - started:.2f}s")
            return

        if args.command == "prepare-blind":
            raw_path = eval_dir / RAW_RETRIEVAL_FILENAME
            raw_runs = load_jsonl(raw_path)
            questions = benchmark_questions_list()
            blind_dataset = build_blind_review_dataset(raw_runs, questions, seed=args.seed)
            blind_path = eval_dir / BLIND_REVIEW_FILENAME
            write_json(blind_path, blind_dataset, source=raw_path, overwrite=args.overwrite)
            summary = blind_dataset["summary"]
            print(f"Saved configuration-blind review dataset to {blind_path}")
            print(
                f"Unique judgments required: {summary['total_unique_judgments']:,} "
                f"(by doc: {summary['unique_judgments_by_doc']}, "
                f"positive Qs: {summary['positive_question_judgments']:,}, "
                f"negative Qs: {summary['negative_question_judgments']:,})"
            )
            return

        if args.command == "report":
            raw_path = eval_dir / RAW_RETRIEVAL_FILENAME
            blind_path = args.blind_file.expanduser() if args.blind_file else eval_dir / BLIND_REVIEW_FILENAME
            raw_runs = load_jsonl(raw_path)
            blind_dataset = json.loads(blind_path.read_text(encoding="utf-8"))
            judged_rows = assemble_judged_rows(raw_runs, blind_dataset)
            judged_path = eval_dir / JUDGED_FILENAME
            save_jsonl(judged_path, judged_rows, overwrite=args.overwrite)
            report = generate_evaluation_report(judged_rows)
            report_path = eval_dir / REPORT_FILENAME
            write_json(report_path, report, source=judged_path, overwrite=args.overwrite)
            print(f"Saved judged rows to {judged_path} and report to {report_path}")
            print(format_evaluation_report(report))
            return
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (FileExistsError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
