"""V2 graded-relevance pilot for the AskAvatar RAG evaluation framework.

Tests whether a 3-tier passage-level rubric (2 = Full support, 1 = Partial support,
0 = No support) improves human–LLM calibration without changing chunking, embeddings,
retrieval, or V1 evaluation artifacts.

All V2 artifacts are stored under ``storage/eval/v2/``:
- ``pilot_dataset.json``              — Canonical 10-question x top-3 unique passages dataset (with internal ranks)
- ``human_review_blind.json``         — Strictly blind, deterministically shuffled sheet for human review
- ``pilot_manifest.json``             — Reproducibility manifest (seed, config, selected questions)
- ``llm_judge_cache.json``            — Atomic resumable per-item cache for GPT-4.1 graded judgments
- ``llm_judgments.json``              — Hidden GPT-4.1 judgments (never loaded by human review UI)
- ``llm_judge_cache_gemini.json``     — Atomic resumable per-item cache for Gemini graded judgments
- ``llm_judgments_gemini.json``       — Hidden Gemini judgments (never loaded by human review UI)
- ``human_review_annotations.json``   — Live autosaved V2 human review progress
- ``human_review_completed.json``     — Validated 30/30 completed V2 human review export
- ``calibration_report.json``         — V2 Human vs GPT-4.1 calibration & nDCG@3 report
- ``calibration_report_gemini.json``  — V2 Human vs Gemini calibration & nDCG@3 report
- ``three_way_comparison_report.json``— Consolidated Human (AI-assisted) vs GPT-4.1 vs Gemini report

CLI workflow:
    uv run python -m app.eval_v2 generate
    uv run python -m app.eval_v2 judge --dry-run
    uv run python -m app.eval_v2 judge
    uv run python -m app.eval_v2 judge --provider gemini --dry-run
    uv run python -m app.eval_v2 judge --provider gemini
    uv run streamlit run app/human_review.py -- --mode v2
    uv run python -m app.eval_v2 compare
    uv run python -m app.eval_v2 compare --provider gemini
    uv run python -m app.eval_v2 compare-models
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from typing import Any, TypedDict

from openai import APIError, OpenAI

from app.embeddings import api_client, format_openai_error
from app.evaluation import DEFAULT_EVAL_DIR, QUESTIONS_FILENAME, RAW_RETRIEVAL_FILENAME, load_jsonl
from app.llm_judge import (
    CHAT_FRAMING_OVERHEAD_TOKENS,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BASE_SECONDS,
    DEFAULT_SAMPLE_SEED,
    JUDGE_MODEL_PRICING_PER_MILLION,
    _get_token_encoder,
    estimate_tokens,
    parse_evidence_claim,
    verify_quote_in_chunk,
)

DEFAULT_V2_DIR = DEFAULT_EVAL_DIR / "v2"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = _PROJECT_ROOT / ".env"
DEFAULT_V2_PILOT_PATH = DEFAULT_V2_DIR / "pilot_dataset.json"
DEFAULT_V2_BLIND_PATH = DEFAULT_V2_DIR / "human_review_blind.json"
DEFAULT_V2_MANIFEST_PATH = DEFAULT_V2_DIR / "pilot_manifest.json"
DEFAULT_V2_LLM_CACHE_PATH = DEFAULT_V2_DIR / "llm_judge_cache.json"
DEFAULT_V2_LLM_OUTPUT_PATH = DEFAULT_V2_DIR / "llm_judgments.json"
DEFAULT_V2_GEMINI_CACHE_PATH = DEFAULT_V2_DIR / "llm_judge_cache_gemini.json"
DEFAULT_V2_GEMINI_OUTPUT_PATH = DEFAULT_V2_DIR / "llm_judgments_gemini.json"
DEFAULT_V2_HUMAN_PROGRESS_PATH = DEFAULT_V2_DIR / "human_review_annotations.json"
DEFAULT_V2_HUMAN_COMPLETED_PATH = DEFAULT_V2_DIR / "human_review_completed.json"
DEFAULT_V2_REPORT_PATH = DEFAULT_V2_DIR / "calibration_report.json"
DEFAULT_V2_GEMINI_REPORT_PATH = DEFAULT_V2_DIR / "calibration_report_gemini.json"
DEFAULT_V2_THREE_WAY_REPORT_PATH = DEFAULT_V2_DIR / "three_way_comparison_report.json"

SUPPORTED_V2_PROVIDERS: tuple[str, ...] = ("openai", "gemini")
DEFAULT_V2_PROVIDER = "openai"
DEFAULT_V2_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "openai": DEFAULT_JUDGE_MODEL,
    "gemini": DEFAULT_V2_GEMINI_MODEL,
}

# Reference API pricing (USD per 1M input / output tokens) for V2 dry-run & cost reporting.
V2_MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    **JUDGE_MODEL_PRICING_PER_MILLION,
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.8-flash": (1.50, 9.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}

DEFAULT_V1_CALIBRATION_PATH = DEFAULT_EVAL_DIR / "human_llm_calibration.json"
DEFAULT_V2_RETRIEVAL_CONFIG = "v3"
DEFAULT_V2_QUESTIONS_PER_DOC = 5
DEFAULT_V2_TOP_K = 3
DEFAULT_V2_SEED = DEFAULT_SAMPLE_SEED

V2_PILOT_VERSION = "v2-pilot-1.0"
V2_PROMPT_VERSION = "v2-graded-1.0"
V2_VALID_SCORES: tuple[int, ...] = (0, 1, 2)
V2_REQUIRED_CATEGORIES: tuple[str, ...] = ("direct", "semantic", "multi", "scenario")
V2_MAX_COMPLETION_TOKENS = 350
V2_GEMINI_MAX_OUTPUT_TOKENS = 1024
V2_ESTIMATED_OUTPUT_TOKENS = 110

V2_SCORE_DEFINITIONS: dict[int, dict[str, str]] = {
    2: {
        "label": "Full support",
        "description": (
            "The passage provides sufficient evidence to answer the entire question, "
            "including semantically equivalent wording."
        ),
    },
    1: {
        "label": "Partial support",
        "description": (
            "The passage provides meaningful evidence for part of the answer "
            "but is insufficient to answer the entire question."
        ),
    },
    0: {
        "label": "No support",
        "description": (
            "The passage is irrelevant or merely provides topical background "
            "without answering the question."
        ),
    },
}

V2_RUBRIC_RULES: list[str] = [
    "2 — Full support: The passage provides sufficient evidence to answer the entire question, including semantically equivalent wording.",
    "1 — Partial support: The passage provides meaningful evidence for part of the answer but is insufficient to answer the entire question.",
    "0 — No support: The passage is irrelevant or merely provides topical background without answering the question.",
    "Evaluate semantic meaning rather than exact keyword matching.",
    "Do not use external knowledge or infer missing passage content.",
    "Do not award support for standalone headings, table-of-contents lines, or topical mentions that do not help answer the question.",
]

V2_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial graded relevance judge for a RAG evaluation pilot.\n\n"
    "Rate how well the ORIGINAL PASSAGE TEXT supports answering the QUESTION using "
    "the three-tier passage-level rubric below:\n\n"
    "2 — Full support:\n"
    "The passage provides sufficient evidence to answer the entire question, "
    "including semantically equivalent wording.\n\n"
    "1 — Partial support:\n"
    "The passage provides meaningful evidence for part of the answer "
    "but is insufficient to answer the entire question.\n\n"
    "0 — No support:\n"
    "The passage is irrelevant or merely provides topical background "
    "without answering the question.\n\n"
    "Evaluation rules:\n"
    "1. Evaluate semantic meaning rather than exact keyword matching.\n"
    "2. Do NOT use external knowledge or infer unstated facts beyond the passage text.\n"
    "3. Use the REFERENCE EVIDENCE CRITERIA as guidance for what constitutes a complete answer.\n"
    "4. Reject standalone headings, table-of-contents entries, and mere topical mentions.\n"
    "5. For score 1 or 2, include 1-3 short exact verbatim excerpts from ORIGINAL PASSAGE TEXT "
    "in supporting_evidence. For score 0, supporting_evidence must be [].\n"
    "6. Keep rationale concise (1-2 sentences) and grounded strictly in the passage.\n"
    "7. Return ONLY valid JSON matching the required schema."
)

V2_JUDGMENT_JSON_SCHEMA: dict[str, Any] = {
    "name": "v2_graded_relevance_judgment",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "integer",
                "enum": [0, 1, 2],
            },
            "rationale": {
                "type": "string",
            },
            "supporting_evidence": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["score", "rationale", "supporting_evidence"],
        "additionalProperties": False,
    },
}

# Fields forbidden in V2 blind human review files so reviewers stay blind to ranks,
# retrieval configuration, distances, and LLM predictions.
V2_FORBIDDEN_BLIND_FIELDS: frozenset[str] = frozenset(
    {
        "original_rank",
        "pilot_rank",
        "rank",
        "distance",
        "similarity",
        "config",
        "collection",
        "collection_name",
        "llm_score",
        "llm_rationale",
        "llm_supporting_evidence",
        "llm_relevance",
        "llm_supported_labels",
        "llm_reasoning",
        "contextual_summary",
        "embedding_text",
        "v1_disagreement_count",
    }
)

REVIEW_STATUS_UNREVIEWED = "unreviewed"
REVIEW_STATUS_REVIEWED = "reviewed"


class V2JudgmentPayload(TypedDict):
    """Structured graded relevance judgment returned by the V2 LLM judge."""

    score: int
    rationale: str
    supporting_evidence: list[str]


class V2JudgeCacheEntry(TypedDict, total=False):
    """Cached per-item V2 LLM judge prediction with invalidation key and usage."""

    cache_key: str
    score: int
    rationale: str
    supporting_evidence: list[str]
    provider: str
    model: str
    model_version: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    updated_at: str


@dataclass(frozen=True)
class V2JudgeRunStats:
    """Observability metrics for V2 LLM judge runs and dry-run estimates."""

    total_items: int
    judged_count: int
    reused_count: int
    failed_count: int
    score_counts: dict[int, int]
    input_tokens: int
    output_tokens: int
    estimated_input_cost_usd: float | None
    estimated_output_cost_usd: float | None
    estimated_total_cost_usd: float | None
    elapsed_seconds: float
    model: str
    prompt_version: str
    dry_run: bool
    provider: str = DEFAULT_V2_PROVIDER
    model_version: str | None = None
    errors: tuple[tuple[str, str], ...] = ()


# Injectable callback for offline testing:
# (model, system_prompt, user_message, review_id) -> (payload_dict, input_tokens, output_tokens)
V2JudgeCallable = Callable[[str, str, str, str], tuple[dict[str, Any], int, int]]
ProgressCallback = Callable[[str], None]


# ---------------------------------------------------------------------------
# 1. Atomic Persistence Helpers
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` via same-directory temp file + fsync + replace."""
    resolved = path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# 2. Deterministic Pilot Dataset Selection & Deduplication
# ---------------------------------------------------------------------------


def _deterministic_tie_key(seed: int, item_id: str) -> str:
    """Compute a stable SHA-256 tie-breaker independent of input ordering."""
    return sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()


def extract_v1_disagreement_counts(calibration: dict[str, Any] | None) -> dict[str, int]:
    """Count prior V1 human–LLM disagreements per ``question_id``."""
    if not calibration or not isinstance(calibration, dict):
        return {}
    counts: Counter[str] = Counter()
    for entry in calibration.get("disagreements", []):
        qid = entry.get("question_id")
        if isinstance(qid, str) and qid:
            counts[qid] += 1
    return dict(counts)


def select_pilot_questions(
    questions: Sequence[dict[str, Any]],
    *,
    v1_disagreement_counts: dict[str, int] | None = None,
    per_doc: int = DEFAULT_V2_QUESTIONS_PER_DOC,
    seed: int = DEFAULT_V2_SEED,
) -> list[dict[str, Any]]:
    """Deterministically select ``per_doc`` positive questions per document (default 5 + 5 = 10).

    Selection strategy:
    1. Exclude negative (out-of-scope) questions with empty evidence.
    2. For each document, first select 1 question from each required category
       (``direct`` [factual], ``semantic``, ``multi`` [comparison], ``scenario``),
       prioritizing questions with prior V1 human–LLM disagreements and breaking ties
       with a seeded SHA-256 key.
    3. Fill remaining per-doc slot(s) from the remaining positive pool for that document,
       again prioritizing prior V1 disagreements with deterministic seeded tie-breaking.
    """
    if per_doc < 1:
        raise ValueError("per_doc must be at least 1")

    dis_counts = v1_disagreement_counts or {}
    positive_by_doc: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        if not q.get("evidence"):
            continue
        positive_by_doc.setdefault(q["doc"], []).append(q)

    docs = sorted(positive_by_doc.keys())
    if not docs:
        raise ValueError("No positive benchmark questions available for V2 pilot selection")

    selected: list[dict[str, Any]] = []
    for doc in docs:
        pool = positive_by_doc[doc]
        if len(pool) < per_doc:
            raise ValueError(
                f"Document {doc!r} has only {len(pool)} positive question(s); need {per_doc}"
            )

        chosen_ids: set[str] = set()
        doc_chosen: list[dict[str, Any]] = []

        def _rank_key(q: dict[str, Any]) -> tuple[int, str]:
            return (-int(dis_counts.get(q["id"], 0)), _deterministic_tie_key(seed, q["id"]))

        # Step 1: Guarantee coverage of factual (direct), semantic, comparison (multi), scenario.
        for category in V2_REQUIRED_CATEGORIES:
            if len(doc_chosen) >= per_doc:
                break
            cat_candidates = [
                q for q in pool if q.get("category") == category and q["id"] not in chosen_ids
            ]
            if cat_candidates:
                cat_candidates.sort(key=_rank_key)
                pick = cat_candidates[0]
                chosen_ids.add(pick["id"])
                doc_chosen.append(pick)

        # Step 2: Top up to per_doc prioritizing remaining V1 disagreement questions.
        remaining = [q for q in pool if q["id"] not in chosen_ids]
        remaining.sort(key=_rank_key)
        for pick in remaining:
            if len(doc_chosen) >= per_doc:
                break
            chosen_ids.add(pick["id"])
            doc_chosen.append(pick)

        selected.extend(doc_chosen)

    return selected


def extract_top_k_unique_passages(
    hits: Sequence[dict[str, Any]],
    *,
    top_k: int = DEFAULT_V2_TOP_K,
) -> list[dict[str, Any]]:
    """Select the top-``top_k`` unique passages preserving original retrieval rank order.

    Deduplicates by both ``chunk_id`` and whitespace-normalized passage text so
    near-identical duplicate chunks never consume multiple slots in the top-3 pool.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    ordered_hits = sorted(hits, key=lambda h: int(h["rank"]))
    seen_chunk_ids: set[str] = set()
    seen_texts: set[str] = set()
    unique_passages: list[dict[str, Any]] = []

    for hit in ordered_hits:
        chunk_id = str(hit["chunk_id"])
        raw_text = str(hit["text"])
        norm_text = " ".join(raw_text.split())
        if not norm_text:
            continue
        if chunk_id in seen_chunk_ids or norm_text in seen_texts:
            continue
        seen_chunk_ids.add(chunk_id)
        seen_texts.add(norm_text)
        unique_passages.append(
            {
                "pilot_rank": len(unique_passages) + 1,
                "original_rank": int(hit["rank"]),
                "chunk_id": chunk_id,
                "text": raw_text,
                "page_number": hit.get("page_number"),
                "source_pages": list(hit.get("source_pages") or []),
                "content_type": hit.get("content_type"),
                "distance": hit.get("distance"),
            }
        )
        if len(unique_passages) == top_k:
            break

    if len(unique_passages) < top_k:
        raise ValueError(
            f"Only {len(unique_passages)} unique passage(s) available; need {top_k}"
        )
    return unique_passages


def build_v2_pilot_datasets(
    *,
    questions: Sequence[dict[str, Any]],
    raw_retrieval_rows: Sequence[dict[str, Any]],
    v1_calibration: dict[str, Any] | None = None,
    retrieval_config: str = DEFAULT_V2_RETRIEVAL_CONFIG,
    per_doc: int = DEFAULT_V2_QUESTIONS_PER_DOC,
    top_k: int = DEFAULT_V2_TOP_K,
    seed: int = DEFAULT_V2_SEED,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build canonical V2 pilot dataset, strictly blind human review sheet, and manifest.

    - ``pilot_dataset`` preserves ``original_rank``, ``pilot_rank``, ``distance``, and
      ``config`` internally for nDCG@3 and auditing.
    - ``human_blind_sheet`` strips all rank/config/distance/LLM metadata and shuffles
      presentation order deterministically using ``seed``.
    """
    dis_counts = extract_v1_disagreement_counts(v1_calibration)
    selected_questions = select_pilot_questions(
        questions,
        v1_disagreement_counts=dis_counts,
        per_doc=per_doc,
        seed=seed,
    )

    retrieval_by_qid: dict[str, dict[str, Any]] = {}
    for row in raw_retrieval_rows:
        if row.get("config") == retrieval_config:
            retrieval_by_qid[row["id"]] = row

    created_at = datetime.now(UTC).isoformat()
    canonical_items: list[dict[str, Any]] = []
    manifest_questions: list[dict[str, Any]] = []

    counter = 0
    for q in selected_questions:
        qid = q["id"]
        if qid not in retrieval_by_qid:
            raise ValueError(
                f"Question {qid!r} missing from raw retrieval data for config {retrieval_config!r}"
            )
        row = retrieval_by_qid[qid]
        unique_passages = extract_top_k_unique_passages(row["hits"], top_k=top_k)

        manifest_questions.append(
            {
                "question_id": qid,
                "doc": q["doc"],
                "category": q["category"],
                "question": q["question"],
                "v1_disagreement_count": int(dis_counts.get(qid, 0)),
                "original_ranks": [p["original_rank"] for p in unique_passages],
            }
        )

        for passage in unique_passages:
            counter += 1
            review_id = f"v2-{counter:04d}"
            canonical_items.append(
                {
                    "review_id": review_id,
                    "question_id": qid,
                    "doc": q["doc"],
                    "category": q["category"],
                    "question": q["question"],
                    "evidence": dict(q["evidence"]),
                    "v1_disagreement_count": int(dis_counts.get(qid, 0)),
                    "config": retrieval_config,
                    "collection_name": row.get("collection_name"),
                    "pilot_rank": passage["pilot_rank"],
                    "original_rank": passage["original_rank"],
                    "chunk_id": passage["chunk_id"],
                    "page_number": passage["page_number"],
                    "source_pages": passage["source_pages"],
                    "content_type": passage["content_type"],
                    "distance": passage["distance"],
                    "text": passage["text"],
                }
            )

    # Deterministically randomize presentation order for blind human review while
    # preserving original retrieval ranks internally in pilot_dataset.json.
    shuffled = copy.deepcopy(canonical_items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    blind_items: list[dict[str, Any]] = []
    for presentation_idx, item in enumerate(shuffled, start=1):
        blind_items.append(
            {
                "review_id": item["review_id"],
                "presentation_index": presentation_idx,
                "question_id": item["question_id"],
                "doc": item["doc"],
                "category": item["category"],
                "question": item["question"],
                "evidence": copy.deepcopy(item["evidence"]),
                "chunk_id": item["chunk_id"],
                "page_number": item["page_number"],
                "source_pages": list(item["source_pages"]),
                "text": item["text"],
                "review_status": REVIEW_STATUS_UNREVIEWED,
                "human_score": None,
                "human_uncertain": False,
                "human_notes": "",
                "reviewed_at": None,
            }
        )

    assert_strictly_blind_v2_dataset({"items": blind_items})

    pilot_dataset = {
        "pilot_version": V2_PILOT_VERSION,
        "created_at": created_at,
        "seed": seed,
        "retrieval_config": retrieval_config,
        "question_count": len(selected_questions),
        "top_k": top_k,
        "item_count": len(canonical_items),
        "rubric": {
            "scale": [0, 1, 2],
            "definitions": V2_SCORE_DEFINITIONS,
            "rules": V2_RUBRIC_RULES,
        },
        "questions": manifest_questions,
        "items": canonical_items,
    }

    human_blind_sheet = {
        "pilot_version": V2_PILOT_VERSION,
        "created_at": created_at,
        "seed": seed,
        "sample_size": len(blind_items),
        "rubric": {
            "scale": [0, 1, 2],
            "definitions": V2_SCORE_DEFINITIONS,
            "rules": V2_RUBRIC_RULES,
        },
        "instructions": (
            "Rate each passage independently on the 0/1/2 graded relevance scale from "
            "the passage text only. Presentation order is randomized; retrieval ranks "
            "and LLM judgments are hidden."
        ),
        "items": blind_items,
    }

    by_doc = Counter(q["doc"] for q in manifest_questions)
    by_category = Counter(q["category"] for q in manifest_questions)
    disagreement_question_count = sum(
        1 for q in manifest_questions if q["v1_disagreement_count"] > 0
    )

    manifest = {
        "pilot_version": V2_PILOT_VERSION,
        "created_at": created_at,
        "seed": seed,
        "retrieval_config": retrieval_config,
        "question_count": len(manifest_questions),
        "top_k": top_k,
        "item_count": len(canonical_items),
        "by_doc": dict(sorted(by_doc.items())),
        "by_category": dict(sorted(by_category.items())),
        "v1_disagreement_question_count": disagreement_question_count,
        "presentation_order_review_ids": [it["review_id"] for it in blind_items],
        "questions": manifest_questions,
    }
    return pilot_dataset, human_blind_sheet, manifest


# ---------------------------------------------------------------------------
# 3. V2 Graded LLM Judge (OpenAI GPT-4.1 & Google Gemini, Strict Schema, Cache)
# ---------------------------------------------------------------------------


def _gemini_thinking_mode(model: str) -> tuple[str, Any] | None:
    """Return the appropriate low-latency thinking setting for a Gemini model family."""
    lower = model.lower()
    if "gemini-3" in lower or "gemini-flash-latest" in lower:
        return ("thinking_level", "MINIMAL")
    if "gemini-2.5-flash" in lower:
        return ("thinking_budget", 0)
    return None


def build_v2_generation_settings(provider: str, model: str) -> dict[str, Any]:
    """Return canonical generation settings recorded in V2 judge artifacts."""
    if provider == "openai":
        return {
            "temperature": 0.0,
            "max_tokens": V2_MAX_COMPLETION_TOKENS,
            "response_format": "json_schema_strict",
        }
    if provider == "gemini":
        settings: dict[str, Any] = {
            "temperature": 0.0,
            "max_output_tokens": V2_GEMINI_MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
            "response_json_schema": True,
        }
        thinking = _gemini_thinking_mode(model)
        if thinking is not None:
            settings[thinking[0]] = thinking[1]
        return settings
    raise ValueError(f"Unsupported V2 judge provider {provider!r}; expected one of {SUPPORTED_V2_PROVIDERS}")


def estimate_v2_judge_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, float | None, float | None]:
    """Compute estimated USD cost for ``(input_tokens, output_tokens)`` across OpenAI & Gemini."""
    pricing = V2_MODEL_PRICING_PER_MILLION.get(model)
    if pricing is None:
        return None, None, None
    in_rate, out_rate = pricing
    in_cost = (input_tokens / 1_000_000) * in_rate
    out_cost = (output_tokens / 1_000_000) * out_rate
    return in_cost, out_cost, in_cost + out_cost


def resolve_v2_provider_paths(provider: str) -> dict[str, Path]:
    """Return default judgment, cache, and calibration report paths for ``provider``."""
    if provider == "openai":
        return {
            "output": DEFAULT_V2_LLM_OUTPUT_PATH,
            "cache": DEFAULT_V2_LLM_CACHE_PATH,
            "report": DEFAULT_V2_REPORT_PATH,
        }
    if provider == "gemini":
        return {
            "output": DEFAULT_V2_GEMINI_OUTPUT_PATH,
            "cache": DEFAULT_V2_GEMINI_CACHE_PATH,
            "report": DEFAULT_V2_GEMINI_REPORT_PATH,
        }
    raise ValueError(f"Unsupported V2 judge provider {provider!r}; expected one of {SUPPORTED_V2_PROVIDERS}")


def load_dotenv_if_present(env_path: Path | None = DEFAULT_ENV_FILE) -> list[str]:
    """Load unset environment variables from a local ``.env`` file without overriding ``os.environ``."""
    if env_path is None:
        return []
    resolved = env_path.expanduser()
    if not resolved.is_file():
        return []

    loaded_keys: list[str] = []
    for raw_line in resolved.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = raw_value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key not in os.environ or not os.environ[key].strip():
            os.environ[key] = value
            loaded_keys.append(key)
    return loaded_keys


def gemini_api_client(*, env_path: Path | None = DEFAULT_ENV_FILE) -> Any:
    """Initialize Google's official ``google-genai`` client from ``GEMINI_API_KEY`` or ``.env``."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        load_dotenv_if_present(env_path)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set (and not found in .env). "
            "Add GEMINI_API_KEY to .env or export it before running `--provider gemini`."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai SDK is not installed. Run `uv sync` or `uv add google-genai`."
        ) from exc
    return genai.Client(api_key=api_key)


def format_gemini_error(exc: Exception) -> str:
    """Format a Google GenAI API error concisely without exposing credentials."""
    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    prefix = f"Gemini API error (code={code}" + (f", status={status}" if status else "") + ")" if code else "Gemini API error"
    return f"{prefix}: {message}"


_NON_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({400, 401, 403, 404})


def _is_retryable_provider_error(exc: Exception) -> bool:
    """Return True for transient API errors, JSON decode errors, or validation errors.

    Fails fast on permanent 4xx configuration/model/auth errors (400, 401, 403, 404).
    """
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return True
    if isinstance(exc, APIError):
        status_code = getattr(exc, "status_code", None)
        if status_code in _NON_RETRYABLE_HTTP_CODES:
            return False
        return True
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in _NON_RETRYABLE_HTTP_CODES:
            return False
        return True
    return False


def _format_provider_error(provider: str, exc: Exception) -> str:
    """Format a provider exception safely for CLI progress and error reporting."""
    if isinstance(exc, APIError):
        return format_openai_error(exc)
    if provider == "gemini":
        try:
            from google.genai import errors as genai_errors

            if isinstance(exc, genai_errors.APIError):
                return format_gemini_error(exc)
        except ImportError:
            pass
    return f"{type(exc).__name__}: {exc}"


def build_v2_judge_user_message(item: dict[str, Any]) -> str:
    """Format strictly blind V2 graded-relevance input preserving reference evidence claims."""
    evidence_lines = "\n".join(
        f"- {parse_evidence_claim(desc)}"
        for _, desc in sorted(item["evidence"].items())
    )
    return (
        f"QUESTION:\n{item['question']}\n\n"
        f"REFERENCE EVIDENCE CRITERIA:\n{evidence_lines}\n\n"
        f"ORIGINAL PASSAGE TEXT:\n{item['text']}"
    )


def compute_v2_cache_key(
    *,
    question_id: str,
    user_message: str,
    model: str,
    provider: str = DEFAULT_V2_PROVIDER,
    prompt_version: str = V2_PROMPT_VERSION,
    system_prompt: str = V2_JUDGE_SYSTEM_PROMPT,
) -> str:
    """Compute a deterministic SHA-256 cache key for one V2 (question, passage) item.

    Preserves the exact OpenAI V2 cache key layout so existing GPT-4.1 caches stay valid.
    """
    prompt_digest = sha256(system_prompt.encode("utf-8")).hexdigest()
    if provider == "openai":
        key_parts = [prompt_version, prompt_digest, model, question_id, user_message]
    else:
        key_parts = [provider, prompt_version, prompt_digest, model, question_id, user_message]
    payload = json.dumps(key_parts, ensure_ascii=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def validate_v2_judgment_payload(
    raw: dict[str, Any],
    *,
    original_text: str | None = None,
) -> V2JudgmentPayload:
    """Validate structured V2 graded relevance JSON ({score, rationale, supporting_evidence})."""
    if not isinstance(raw, dict):
        raise ValueError("V2 judge response must be a JSON object")

    score = raw.get("score")
    rationale = raw.get("rationale")
    supporting = raw.get("supporting_evidence")

    if type(score) is not int or score not in V2_VALID_SCORES:
        raise ValueError(f"Invalid V2 score {score!r}; expected integer in {V2_VALID_SCORES}")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("rationale must be a nonblank string")
    if not isinstance(supporting, list) or not all(isinstance(x, str) for x in supporting):
        raise ValueError("supporting_evidence must be a list of strings")

    cleaned_evidence = [" ".join(item.strip().split()) for item in supporting if item.strip()]
    if len(cleaned_evidence) != len(supporting):
        raise ValueError("supporting_evidence entries must be nonblank strings")

    if score == 0:
        if cleaned_evidence:
            raise ValueError("supporting_evidence must be empty ([]) when score is 0")
    else:
        if not cleaned_evidence:
            raise ValueError(
                f"supporting_evidence must contain at least one verbatim excerpt when score is {score}"
            )
        if original_text is not None:
            for quote in cleaned_evidence:
                if not verify_quote_in_chunk(quote, original_text):
                    raise ValueError(
                        "supporting_evidence excerpt was not found verbatim in original passage text"
                    )

    return {
        "score": score,
        "rationale": " ".join(rationale.strip().split()),
        "supporting_evidence": cleaned_evidence,
    }


def load_v2_judge_cache(cache_path: Path) -> dict[str, V2JudgeCacheEntry]:
    """Load persisted per-item V2 judge cache if present."""
    resolved = cache_path.expanduser()
    if not resolved.exists():
        return {}
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in V2 judge cache {resolved}")
    valid: dict[str, V2JudgeCacheEntry] = {}
    for review_id, entry in data.items():
        if (
            isinstance(review_id, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("cache_key"), str)
            and type(entry.get("score")) is int
            and entry.get("score") in V2_VALID_SCORES
            and isinstance(entry.get("rationale"), str)
            and isinstance(entry.get("supporting_evidence"), list)
        ):
            valid[review_id] = entry  # type: ignore[assignment]
    return valid


def request_v2_llm_judgment(
    client: OpenAI,
    *,
    model: str,
    system_prompt: str,
    user_message: str,
) -> tuple[dict[str, Any], int, int, str]:
    """Call OpenAI Chat Completions with strict JSON schema for V2 graded relevance."""
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=V2_MAX_COMPLETION_TOKENS,
        response_format={
            "type": "json_schema",
            "json_schema": V2_JUDGMENT_JSON_SCHEMA,
        },
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    if not response.choices:
        raise ValueError("OpenAI returned an empty choices list")
    content = response.choices[0].message.content or ""
    parsed = json.loads(content)

    usage = getattr(response, "usage", None)
    raw_in = getattr(usage, "prompt_tokens", None)
    raw_out = getattr(usage, "completion_tokens", None)
    in_tok = int(raw_in) if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
    out_tok = int(raw_out) if isinstance(raw_out, int) and not isinstance(raw_out, bool) else 0
    resolved_model = str(getattr(response, "model", None) or model)
    return parsed, in_tok, out_tok, resolved_model


def request_v2_gemini_judgment(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_message: str,
) -> tuple[dict[str, Any], int, int, str]:
    """Call Google GenAI SDK with strict JSON schema matching GPT-4.1's V2 rubric."""
    from google.genai import types as genai_types

    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": 0.0,
        "max_output_tokens": V2_GEMINI_MAX_OUTPUT_TOKENS,
        "response_mime_type": "application/json",
        "response_json_schema": V2_JUDGMENT_JSON_SCHEMA["schema"],
    }
    thinking = _gemini_thinking_mode(model)
    if thinking is not None:
        key, val = thinking
        if key == "thinking_level":
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_level=getattr(genai_types.ThinkingLevel, val)
            )
        else:
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_budget=int(val)
            )

    response = client.models.generate_content(
        model=model,
        contents=user_message,
        config=genai_types.GenerateContentConfig(**config_kwargs),
    )
    content = getattr(response, "text", None) or ""
    if not content.strip():
        raise ValueError("Gemini returned an empty response text")
    parsed = json.loads(content)

    usage = getattr(response, "usage_metadata", None)
    raw_in = getattr(usage, "prompt_token_count", None)
    raw_cand = getattr(usage, "candidates_token_count", None)
    raw_thoughts = getattr(usage, "thoughts_token_count", None)
    in_tok = int(raw_in) if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
    cand_tok = int(raw_cand) if isinstance(raw_cand, int) and not isinstance(raw_cand, bool) else 0
    thought_tok = (
        int(raw_thoughts)
        if isinstance(raw_thoughts, int) and not isinstance(raw_thoughts, bool)
        else 0
    )
    resolved_model = str(getattr(response, "model_version", None) or model)
    return parsed, in_tok, cand_tok + thought_tok, resolved_model


def _judge_v2_item_with_retries(
    *,
    review_id: str,
    provider: str,
    model: str,
    system_prompt: str,
    user_message: str,
    original_text: str,
    max_retries: int,
    retry_base_seconds: float,
    client_holder: list[Any],
    judge_fn: V2JudgeCallable | None,
) -> tuple[V2JudgmentPayload, int, int, str]:
    """Execute one V2 LLM judge call with bounded exponential backoff retries."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            if judge_fn is not None:
                raw_payload, in_tok, out_tok = judge_fn(
                    model, system_prompt, user_message, review_id
                )
                resolved_model = model
            elif provider == "openai":
                if client_holder[0] is None:
                    client_holder[0] = api_client()
                raw_payload, in_tok, out_tok, resolved_model = request_v2_llm_judgment(
                    client_holder[0],
                    model=model,
                    system_prompt=system_prompt,
                    user_message=user_message,
                )
            elif provider == "gemini":
                if client_holder[0] is None:
                    client_holder[0] = gemini_api_client()
                raw_payload, in_tok, out_tok, resolved_model = request_v2_gemini_judgment(
                    client_holder[0],
                    model=model,
                    system_prompt=system_prompt,
                    user_message=user_message,
                )
            else:
                raise ValueError(
                    f"Unsupported V2 judge provider {provider!r}; expected one of {SUPPORTED_V2_PROVIDERS}"
                )
            validated = validate_v2_judgment_payload(raw_payload, original_text=original_text)
            return validated, in_tok, out_tok, resolved_model
        except Exception as exc:
            if not _is_retryable_provider_error(exc):
                raise
            last_error = exc
            if attempt < max_retries and retry_base_seconds > 0:
                sleep(retry_base_seconds * (2**attempt))
    assert last_error is not None
    raise last_error


def judge_v2_pilot_dataset(
    pilot_dataset: dict[str, Any],
    *,
    provider: str = DEFAULT_V2_PROVIDER,
    model: str | None = None,
    cache_path: Path | None = None,
    dry_run: bool = False,
    refresh_cache: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    max_workers: int = 1,
    judge_fn: V2JudgeCallable | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], V2JudgeRunStats]:
    """Judge every item in ``pilot_dataset`` with the V2 0/1/2 rubric and atomic caching."""
    if provider not in SUPPORTED_V2_PROVIDERS:
        raise ValueError(
            f"Unsupported V2 judge provider {provider!r}; expected one of {SUPPORTED_V2_PROVIDERS}"
        )
    resolved_model_name = model or DEFAULT_PROVIDER_MODELS[provider]
    generation_settings = build_v2_generation_settings(provider, resolved_model_name)

    t0 = perf_counter()
    items = pilot_dataset["items"]
    total_items = len(items)
    cache = (
        {}
        if (refresh_cache or cache_path is None)
        else load_v2_judge_cache(cache_path)
    )
    encoder = _get_token_encoder(resolved_model_name)
    sys_tokens = estimate_tokens(V2_JUDGE_SYSTEM_PROMPT, encoder)

    pending: list[tuple[int, dict[str, Any], str, str]] = []
    judgments_map: dict[str, dict[str, Any]] = {}
    reused_count = 0
    total_in_tokens = 0
    total_out_tokens = 0
    score_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    observed_model_version: str | None = None

    for item_pos, item in enumerate(items, start=1):
        rid = item["review_id"]
        user_msg = build_v2_judge_user_message(item)
        cache_key = compute_v2_cache_key(
            question_id=item["question_id"],
            user_message=user_msg,
            model=resolved_model_name,
            provider=provider,
        )
        cached = cache.get(rid)
        if cached is not None and cached.get("cache_key") == cache_key:
            try:
                validated = validate_v2_judgment_payload(
                    {
                        "score": cached["score"],
                        "rationale": cached["rationale"],
                        "supporting_evidence": cached["supporting_evidence"],
                    },
                    original_text=item["text"],
                )
            except ValueError:
                cached = None
            else:
                reused_count += 1
                score_counts[validated["score"]] += 1
                total_in_tokens += int(cached.get("input_tokens", 0))
                total_out_tokens += int(cached.get("output_tokens", 0))
                if observed_model_version is None and cached.get("model_version"):
                    observed_model_version = str(cached["model_version"])
                judgments_map[rid] = {
                    "review_id": rid,
                    "question_id": item["question_id"],
                    "doc": item["doc"],
                    "category": item["category"],
                    "chunk_id": item["chunk_id"],
                    "pilot_rank": item["pilot_rank"],
                    "original_rank": item["original_rank"],
                    "score": validated["score"],
                    "rationale": validated["rationale"],
                    "supporting_evidence": validated["supporting_evidence"],
                }
                if progress_callback is not None and not dry_run:
                    progress_callback(
                        f"[{item_pos}/{total_items}] Reused cached judgment for {rid} "
                        f"({item['question_id']}) -> score={validated['score']}"
                    )
                continue

        pending.append((item_pos, item, user_msg, cache_key))

    if dry_run:
        est_in = total_in_tokens
        est_out = total_out_tokens
        for _, _, user_msg, _ in pending:
            est_in += sys_tokens + estimate_tokens(user_msg, encoder) + CHAT_FRAMING_OVERHEAD_TOKENS
            est_out += V2_ESTIMATED_OUTPUT_TOKENS
        in_cost, out_cost, tot_cost = estimate_v2_judge_cost_usd(
            resolved_model_name, est_in, est_out
        )
        stats = V2JudgeRunStats(
            total_items=total_items,
            judged_count=0,
            reused_count=reused_count,
            failed_count=0,
            score_counts=score_counts,
            input_tokens=est_in,
            output_tokens=est_out,
            estimated_input_cost_usd=in_cost,
            estimated_output_cost_usd=out_cost,
            estimated_total_cost_usd=tot_cost,
            elapsed_seconds=round(perf_counter() - t0, 3),
            model=resolved_model_name,
            prompt_version=V2_PROMPT_VERSION,
            dry_run=True,
            provider=provider,
            model_version=observed_model_version or resolved_model_name,
        )
        return {
            "pilot_version": pilot_dataset.get("pilot_version", V2_PILOT_VERSION),
            "dry_run": True,
            "provider": provider,
            "judge_model": resolved_model_name,
            "model_version": observed_model_version or resolved_model_name,
            "prompt_version": V2_PROMPT_VERSION,
            "generation_settings": generation_settings,
            "judgments": judgments_map,
        }, stats

    client_holder: list[Any] = [None]
    judged_count = 0
    failed_count = 0
    errors_list: list[tuple[str, str]] = []

    def _run_one(
        task: tuple[int, dict[str, Any], str, str],
    ) -> tuple[
        int,
        dict[str, Any],
        str,
        V2JudgmentPayload | None,
        int,
        int,
        str | None,
        float,
        Exception | None,
    ]:
        item_pos, item, user_msg, cache_key = task
        item_t0 = perf_counter()
        try:
            validated, in_tok, out_tok, model_ver = _judge_v2_item_with_retries(
                review_id=item["review_id"],
                provider=provider,
                model=resolved_model_name,
                system_prompt=V2_JUDGE_SYSTEM_PROMPT,
                user_message=user_msg,
                original_text=item["text"],
                max_retries=max_retries,
                retry_base_seconds=retry_base_seconds,
                client_holder=client_holder,
                judge_fn=judge_fn,
            )
            return (
                item_pos,
                item,
                cache_key,
                validated,
                in_tok,
                out_tok,
                model_ver,
                perf_counter() - item_t0,
                None,
            )
        except Exception as exc:
            return (
                item_pos,
                item,
                cache_key,
                None,
                0,
                0,
                None,
                perf_counter() - item_t0,
                exc,
            )

    worker_count = max(1, int(max_workers))
    if worker_count == 1:
        results_iter = (_run_one(task) for task in pending)
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_run_one, task) for task in pending]
            results_iter = iter([f.result() for f in as_completed(futures)])

    for (
        item_pos,
        item,
        cache_key,
        validated,
        in_tok,
        out_tok,
        model_ver,
        item_elapsed,
        err,
    ) in results_iter:
        rid = item["review_id"]
        if err is not None or validated is None:
            failed_count += 1
            err_msg = _format_provider_error(provider, err) if err is not None else "Unknown error"
            errors_list.append((rid, err_msg))
            if progress_callback is not None:
                progress_callback(
                    f"[{item_pos}/{total_items}] Judging {rid} ({item['question_id']})... "
                    f"FAILED in {item_elapsed:.1f}s: {err_msg}"
                )
            continue

        judged_count += 1
        score_counts[validated["score"]] += 1
        total_in_tokens += in_tok
        total_out_tokens += out_tok
        if observed_model_version is None and model_ver:
            observed_model_version = model_ver

        if progress_callback is not None:
            progress_callback(
                f"[{item_pos}/{total_items}] Judging {rid} ({item['question_id']})... "
                f"completed in {item_elapsed:.1f}s (score={validated['score']})"
            )

        cache[rid] = {
            "cache_key": cache_key,
            "score": validated["score"],
            "rationale": validated["rationale"],
            "supporting_evidence": validated["supporting_evidence"],
            "provider": provider,
            "model": resolved_model_name,
            "model_version": model_ver or resolved_model_name,
            "prompt_version": V2_PROMPT_VERSION,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        if cache_path is not None:
            write_json_atomic(cache_path, cache)

        judgments_map[rid] = {
            "review_id": rid,
            "question_id": item["question_id"],
            "doc": item["doc"],
            "category": item["category"],
            "chunk_id": item["chunk_id"],
            "pilot_rank": item["pilot_rank"],
            "original_rank": item["original_rank"],
            "score": validated["score"],
            "rationale": validated["rationale"],
            "supporting_evidence": validated["supporting_evidence"],
        }

    in_cost, out_cost, tot_cost = estimate_v2_judge_cost_usd(
        resolved_model_name, total_in_tokens, total_out_tokens
    )
    final_model_version = observed_model_version or resolved_model_name
    stats = V2JudgeRunStats(
        total_items=total_items,
        judged_count=judged_count,
        reused_count=reused_count,
        failed_count=failed_count,
        score_counts=score_counts,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_input_cost_usd=in_cost,
        estimated_output_cost_usd=out_cost,
        estimated_total_cost_usd=tot_cost,
        elapsed_seconds=round(perf_counter() - t0, 3),
        model=resolved_model_name,
        prompt_version=V2_PROMPT_VERSION,
        dry_run=False,
        provider=provider,
        model_version=final_model_version,
        errors=tuple(errors_list),
    )

    ordered_judgments = {
        item["review_id"]: judgments_map[item["review_id"]]
        for item in items
        if item["review_id"] in judgments_map
    }
    output_payload = {
        "pilot_version": pilot_dataset.get("pilot_version", V2_PILOT_VERSION),
        "created_at": datetime.now(UTC).isoformat(),
        "provider": provider,
        "judge_model": resolved_model_name,
        "model_version": final_model_version,
        "prompt_version": V2_PROMPT_VERSION,
        "generation_settings": generation_settings,
        "item_count": len(ordered_judgments),
        "score_counts": {str(k): v for k, v in sorted(score_counts.items())},
        "token_usage": {
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "estimated_total_cost_usd": round(tot_cost, 6) if tot_cost is not None else None,
        },
        "judgments": ordered_judgments,
    }
    return output_payload, stats


def format_v2_judge_summary(stats: V2JudgeRunStats) -> str:
    """Format a concise summary for V2 LLM judge runs or dry-run cost estimates."""
    mode = "DRY RUN" if stats.dry_run else "COMPLETED"
    cost_str = (
        f"${stats.estimated_total_cost_usd:.4f}"
        if stats.estimated_total_cost_usd is not None
        else "unknown"
    )
    lines = [
        f"=== V2 Graded LLM Judge ({mode}) ===",
        f"Provider: {stats.provider} | Model: {stats.model} | Prompt: {stats.prompt_version}",
        (
            f"Items: total={stats.total_items}, newly_judged={stats.judged_count}, "
            f"reused_cache={stats.reused_count}, failed={stats.failed_count}"
        ),
        f"Scores: 2={stats.score_counts[2]}, 1={stats.score_counts[1]}, 0={stats.score_counts[0]}",
        f"Tokens: input={stats.input_tokens}, output={stats.output_tokens} | Est. cost: {cost_str}",
        f"Elapsed: {stats.elapsed_seconds:.2f}s",
    ]
    if stats.errors:
        lines.append("Failures:")
        for rid, msg in stats.errors:
            lines.append(f"  - {rid}: {msg}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. V2 Human Review Session Persistence, Blindness, and Completion Gate
# ---------------------------------------------------------------------------


def assert_strictly_blind_v2_dataset(dataset: dict[str, Any]) -> None:
    """Reject any V2 dataset containing retrieval ranks, distances, config, or LLM scores."""
    if not isinstance(dataset, dict):
        raise ValueError("V2 blind review dataset must be a JSON object with an 'items' list")
    if "judgments" in dataset:
        raise ValueError("Refusing to load V2 LLM judgments file into the blind human review UI")
    if not isinstance(dataset.get("items"), list):
        raise ValueError("V2 blind review dataset must be a JSON object with an 'items' list")

    for item in dataset["items"]:
        if not isinstance(item, dict):
            raise ValueError("Each V2 blind review item must be a JSON object")
        leaked = V2_FORBIDDEN_BLIND_FIELDS.intersection(item.keys())
        if leaked:
            raise ValueError(
                f"V2 blindness violation on {item.get('review_id')!r}: "
                f"forbidden field(s) present: {sorted(leaked)}"
            )


def load_v2_blind_sheet(blind_path: Path = DEFAULT_V2_BLIND_PATH) -> dict[str, Any]:
    """Load and validate the strictly blind V2 human review sheet without modifying it."""
    resolved = blind_path.expanduser()
    if not resolved.exists():
        raise FileNotFoundError(
            f"V2 blind review dataset not found at {resolved}. "
            "Run `uv run python -m app.eval_v2 generate` first."
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    assert_strictly_blind_v2_dataset(data)
    return data


def _initialize_v2_item_state(raw_item: dict[str, Any]) -> dict[str, Any]:
    """Normalize a V2 item record while keeping unreviewed (None) distinct from score 0."""
    item = copy.deepcopy(raw_item)
    status = item.get("review_status")
    raw_score = item.get("human_score")

    if status not in (REVIEW_STATUS_UNREVIEWED, REVIEW_STATUS_REVIEWED):
        status = (
            REVIEW_STATUS_REVIEWED
            if (type(raw_score) is int and raw_score in V2_VALID_SCORES)
            else REVIEW_STATUS_UNREVIEWED
        )

    if status == REVIEW_STATUS_UNREVIEWED:
        item["review_status"] = REVIEW_STATUS_UNREVIEWED
        item["human_score"] = None
        item["human_uncertain"] = bool(item.get("human_uncertain", False))
        item["human_notes"] = str(item.get("human_notes") or "")
        item["reviewed_at"] = None
    else:
        if type(raw_score) is not int or raw_score not in V2_VALID_SCORES:
            raise ValueError(
                f"Corrupted V2 progress on {item.get('review_id')!r}: "
                f"reviewed item has invalid human_score={raw_score!r}"
            )
        item["review_status"] = REVIEW_STATUS_REVIEWED
        item["human_score"] = raw_score
        item["human_uncertain"] = bool(item.get("human_uncertain", False))
        item["human_notes"] = str(item.get("human_notes") or "")
        item["reviewed_at"] = item.get("reviewed_at")
    return item


def compute_v2_review_summary(session: dict[str, Any]) -> dict[str, Any]:
    """Compute live V2 review progress counts and completion state."""
    items = session["items"]
    total = len(items)
    reviewed = 0
    unreviewed_indices: list[int] = []
    uncertain_indices: list[int] = []
    by_score = {"0": 0, "1": 0, "2": 0}

    for idx, item in enumerate(items):
        if item.get("human_uncertain"):
            uncertain_indices.append(idx)
        if item.get("review_status") == REVIEW_STATUS_REVIEWED:
            reviewed += 1
            sc = item.get("human_score")
            if type(sc) is int and sc in V2_VALID_SCORES:
                by_score[str(sc)] += 1
        else:
            unreviewed_indices.append(idx)

    return {
        "total": total,
        "reviewed": reviewed,
        "unreviewed": total - reviewed,
        "uncertain": len(uncertain_indices),
        "by_score": by_score,
        "is_complete": total > 0 and reviewed == total,
        "unreviewed_indices": unreviewed_indices,
        "uncertain_indices": uncertain_indices,
    }


def load_or_init_v2_review_session(
    blind_path: Path = DEFAULT_V2_BLIND_PATH,
    progress_path: Path = DEFAULT_V2_HUMAN_PROGRESS_PATH,
) -> dict[str, Any]:
    """Load an interrupted V2 review session or initialize cleanly from ``blind_path``."""
    blind_data = load_v2_blind_sheet(blind_path)
    resolved_progress = progress_path.expanduser()

    saved_by_id: dict[str, dict[str, Any]] = {}
    if resolved_progress.exists():
        saved_data = json.loads(resolved_progress.read_text(encoding="utf-8"))
        assert_strictly_blind_v2_dataset(saved_data)
        saved_by_id = {item["review_id"]: item for item in saved_data["items"]}

    merged_items: list[dict[str, Any]] = []
    for base_item in blind_data["items"]:
        rid = base_item["review_id"]
        merged = copy.deepcopy(base_item)
        if rid in saved_by_id:
            saved_item = saved_by_id[rid]
            if saved_item.get("chunk_id") != base_item["chunk_id"]:
                raise ValueError(
                    f"V2 progress mismatch on {rid}: chunk_id does not match blind dataset"
                )
            for field in (
                "review_status",
                "human_score",
                "human_uncertain",
                "human_notes",
                "reviewed_at",
            ):
                if field in saved_item:
                    merged[field] = saved_item[field]
        merged_items.append(_initialize_v2_item_state(merged))

    session = copy.deepcopy(blind_data)
    session["source_blind_file"] = str(blind_path.expanduser())
    session["items"] = merged_items
    session["review_progress"] = compute_v2_review_summary(session)
    return session


def record_v2_human_judgment(
    session: dict[str, Any],
    *,
    review_id: str,
    score: int | None,
    uncertain: bool = False,
    notes: str = "",
    progress_path: Path | None = None,
    completed_path: Path | None = None,
) -> dict[str, Any]:
    """Validate, record, and atomically persist a V2 graded rating (0, 1, or 2)."""
    target_item: dict[str, Any] | None = None
    for item in session["items"]:
        if item["review_id"] == review_id:
            target_item = item
            break
    if target_item is None:
        raise ValueError(f"Unknown V2 review_id {review_id!r}")

    if score is None:
        raise ValueError("Select a rating (2 — Full support, 1 — Partial support, or 0 — No support) before saving")
    if type(score) is not int or score not in V2_VALID_SCORES:
        raise ValueError(f"Invalid rating {score!r}; expected 0, 1, or 2")

    target_item["review_status"] = REVIEW_STATUS_REVIEWED
    target_item["human_score"] = score
    target_item["human_uncertain"] = bool(uncertain)
    target_item["human_notes"] = notes.strip()
    target_item["reviewed_at"] = datetime.now(UTC).isoformat()

    summary = compute_v2_review_summary(session)
    session["review_progress"] = summary
    session["updated_at"] = target_item["reviewed_at"]

    if progress_path is not None:
        write_json_atomic(progress_path, session)
    if completed_path is not None and summary["is_complete"]:
        export_v2_completed_review(session, completed_path)

    return target_item


def validate_v2_ready_for_comparison(
    session: dict[str, Any],
    *,
    expected_item_count: int | None = None,
) -> None:
    """Block comparison unless every single V2 item has a valid explicit 0/1/2 rating."""
    assert_strictly_blind_v2_dataset(session)
    items = session["items"]
    if not items:
        raise ValueError("V2 review session contains no items")
    if expected_item_count is not None and len(items) != expected_item_count:
        raise ValueError(
            f"V2 comparison blocked: expected {expected_item_count} items, found {len(items)}"
        )

    unreviewed_ids: list[str] = []
    for item in items:
        rid = item["review_id"]
        if item.get("review_status") != REVIEW_STATUS_REVIEWED:
            unreviewed_ids.append(rid)
            continue
        sc = item.get("human_score")
        if type(sc) is not int or sc not in V2_VALID_SCORES:
            raise ValueError(f"Invalid human_score {sc!r} on reviewed item {rid}")

    if unreviewed_ids:
        preview = ", ".join(unreviewed_ids[:5])
        suffix = "..." if len(unreviewed_ids) > 5 else ""
        raise ValueError(
            f"V2 comparison is blocked: {len(unreviewed_ids)} of {len(items)} "
            f"item(s) remain unreviewed ({preview}{suffix})."
        )


def export_v2_completed_review(
    session: dict[str, Any],
    output_path: Path = DEFAULT_V2_HUMAN_COMPLETED_PATH,
) -> dict[str, Any]:
    """Validate 100% completion and atomically export V2 human review judgments."""
    validate_v2_ready_for_comparison(session)
    export_payload = copy.deepcopy(session)
    export_payload["completed_at"] = datetime.now(UTC).isoformat()
    export_payload["review_progress"] = compute_v2_review_summary(session)
    write_json_atomic(output_path, export_payload)
    return export_payload


def find_v2_resume_index(session: dict[str, Any]) -> int:
    """Return the first unreviewed V2 item index, or 0 if all items are reviewed."""
    summary = compute_v2_review_summary(session)
    if summary["unreviewed_indices"]:
        return summary["unreviewed_indices"][0]
    return 0


def filtered_v2_item_indices(session: dict[str, Any], filter_mode: str) -> list[int]:
    """Return V2 item indices matching ``all``, ``unreviewed``, or ``uncertain``."""
    items = session["items"]
    if filter_mode == "unreviewed":
        return [
            idx
            for idx, item in enumerate(items)
            if item.get("review_status") != REVIEW_STATUS_REVIEWED
        ]
    if filter_mode == "uncertain":
        return [idx for idx, item in enumerate(items) if item.get("human_uncertain")]
    return list(range(len(items)))


# ---------------------------------------------------------------------------
# 5. V2 Calibration & Ranking Metrics
# ---------------------------------------------------------------------------


def compute_confusion_matrix_3x3(
    human_scores: Sequence[int],
    llm_scores: Sequence[int],
) -> list[list[int]]:
    """Compute a 3x3 confusion matrix (rows = human 0,1,2; cols = LLM 0,1,2)."""
    if len(human_scores) != len(llm_scores) or not human_scores:
        raise ValueError("human_scores and llm_scores must be non-empty sequences of equal length")
    matrix = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for h, l in zip(human_scores, llm_scores, strict=True):
        if type(h) is not int or h not in V2_VALID_SCORES:
            raise ValueError(f"Invalid human score {h!r}")
        if type(l) is not int or l not in V2_VALID_SCORES:
            raise ValueError(f"Invalid LLM score {l!r}")
        matrix[h][l] += 1
    return matrix


def compute_linearly_weighted_cohens_kappa(
    human_scores: Sequence[int],
    llm_scores: Sequence[int],
) -> float:
    """Compute linearly weighted Cohen's Kappa for ordinal ratings {0, 1, 2}.

    Linear disagreement weights: ``w(i, j) = |i - j| / 2`` so exact matches carry
    weight 0.0, adjacent disagreements (0 vs 1, 1 vs 2) carry weight 0.5, and
    extreme disagreements (0 vs 2) carry weight 1.0.
    """
    matrix = compute_confusion_matrix_3x3(human_scores, llm_scores)
    n = len(human_scores)
    row_totals = [sum(matrix[i]) for i in range(3)]
    col_totals = [sum(matrix[i][j] for i in range(3)) for j in range(3)]

    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for i in range(3):
        for j in range(3):
            weight = abs(i - j) / 2.0
            observed_disagreement += weight * (matrix[i][j] / n)
            expected_disagreement += weight * ((row_totals[i] / n) * (col_totals[j] / n))

    if math.isclose(expected_disagreement, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed_disagreement, 0.0, abs_tol=1e-12) else 0.0
    return 1.0 - (observed_disagreement / expected_disagreement)


def compute_dcg_at_k(relevances: Sequence[int], k: int = 3) -> float:
    """Compute DCG@k using exponential gain ``(2^rel - 1) / log2(rank + 1)``."""
    total = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if type(rel) is not int or rel not in V2_VALID_SCORES:
            raise ValueError(f"Invalid relevance grade {rel!r}")
        total += ((2**rel) - 1) / math.log2(rank + 1)
    return total


def compute_ndcg_at_k(relevances: Sequence[int], k: int = 3) -> tuple[float, float, float | None]:
    """Compute ``(dcg@k, idcg@k, ndcg@k)`` over the judged passage pool.

    The ideal ranking (IDCG@k) is strictly limited to the judged passages for that
    question. When all judged passages have score 0 (``idcg == 0``), returns
    ``ndcg = None`` so all-zero questions can be reported separately.
    """
    dcg = compute_dcg_at_k(relevances, k=k)
    ideal = sorted(relevances[:k], reverse=True)
    idcg = compute_dcg_at_k(ideal, k=k)
    if math.isclose(idcg, 0.0, abs_tol=1e-12):
        return dcg, 0.0, None
    return dcg, idcg, dcg / idcg


def _rating_distribution(scores: Sequence[int]) -> dict[str, Any]:
    n = len(scores)
    counts = Counter(scores)
    return {
        "counts": {str(level): int(counts[level]) for level in V2_VALID_SCORES},
        "proportions": {
            str(level): round(counts[level] / n, 4) if n else 0.0 for level in V2_VALID_SCORES
        },
        "mean_score": round(sum(scores) / n, 4) if n else 0.0,
    }


def _summarize_ndcg_group(
    question_rows: Sequence[dict[str, Any]],
    *,
    prefix: str,
) -> dict[str, Any]:
    """Summarize nDCG@3 across questions while explicitly separating all-zero questions."""
    non_zero_values: list[float] = []
    all_zero_qids: list[str] = []
    for row in question_rows:
        if row[f"{prefix}_all_zero"]:
            all_zero_qids.append(row["question_id"])
        else:
            val = row[f"{prefix}_ndcg_at_3"]
            assert val is not None
            non_zero_values.append(float(val))

    total_q = len(question_rows)
    mean_excl = (
        round(sum(non_zero_values) / len(non_zero_values), 4) if non_zero_values else None
    )
    mean_incl_zero = (
        round(sum(non_zero_values) / total_q, 4) if total_q > 0 else None
    )
    return {
        "question_count": total_q,
        "non_zero_question_count": len(non_zero_values),
        "all_zero_question_count": len(all_zero_qids),
        "all_zero_questions": all_zero_qids,
        "mean_ndcg_at_3_excluding_all_zero": mean_excl,
        "mean_ndcg_at_3_all_zero_as_zero": mean_incl_zero,
    }


def compare_v2_human_and_llm(
    *,
    pilot_dataset: dict[str, Any],
    human_completed: dict[str, Any],
    llm_judgments: dict[str, Any],
) -> dict[str, Any]:
    """Compute all V2 calibration, ranking (nDCG@3), per-question, and disagreement metrics."""
    canonical_items = pilot_dataset["items"]
    validate_v2_ready_for_comparison(human_completed, expected_item_count=len(canonical_items))

    human_by_id = {item["review_id"]: item for item in human_completed["items"]}
    llm_map = llm_judgments.get("judgments")
    if not isinstance(llm_map, dict):
        raise ValueError("LLM judgments payload must contain a 'judgments' mapping")

    aligned: list[dict[str, Any]] = []
    for base in canonical_items:
        rid = base["review_id"]
        if rid not in human_by_id:
            raise ValueError(f"Human review missing item {rid!r}")
        if rid not in llm_map:
            raise ValueError(f"LLM judgments missing item {rid!r}")

        h_item = human_by_id[rid]
        l_item = llm_map[rid]
        if h_item.get("chunk_id") != base["chunk_id"]:
            raise ValueError(f"Chunk mismatch between human review and pilot dataset on {rid!r}")
        if l_item.get("chunk_id") != base["chunk_id"]:
            raise ValueError(f"Chunk mismatch between LLM judgments and pilot dataset on {rid!r}")

        h_score = h_item["human_score"]
        l_score = l_item["score"]
        if type(h_score) is not int or h_score not in V2_VALID_SCORES:
            raise ValueError(f"Invalid human_score {h_score!r} on {rid!r}")
        if type(l_score) is not int or l_score not in V2_VALID_SCORES:
            raise ValueError(f"Invalid LLM score {l_score!r} on {rid!r}")

        aligned.append(
            {
                "review_id": rid,
                "question_id": base["question_id"],
                "doc": base["doc"],
                "category": base["category"],
                "question": base["question"],
                "evidence": base["evidence"],
                "v1_disagreement_count": int(base.get("v1_disagreement_count", 0)),
                "pilot_rank": int(base["pilot_rank"]),
                "original_rank": int(base["original_rank"]),
                "chunk_id": base["chunk_id"],
                "human_score": h_score,
                "llm_score": l_score,
                "human_flagged": bool(h_item.get("human_uncertain", False)),
                "human_notes": str(h_item.get("human_notes") or ""),
                "llm_rationale": str(l_item.get("rationale") or ""),
                "llm_supporting_evidence": list(l_item.get("supporting_evidence") or []),
            }
        )

    human_scores = [row["human_score"] for row in aligned]
    llm_scores = [row["llm_score"] for row in aligned]
    n = len(aligned)
    exact_matches = sum(1 for h, l in zip(human_scores, llm_scores, strict=True) if h == l)
    exact_agreement = round(exact_matches / n, 4)
    linear_kappa = round(compute_linearly_weighted_cohens_kappa(human_scores, llm_scores), 4)
    cm = compute_confusion_matrix_3x3(human_scores, llm_scores)

    # Group by question preserving original retrieval rank order (pilot_rank 1..3).
    by_qid: dict[str, list[dict[str, Any]]] = {}
    for row in aligned:
        by_qid.setdefault(row["question_id"], []).append(row)

    per_question: list[dict[str, Any]] = []
    for q_meta in pilot_dataset.get("questions", []):
        qid = q_meta["question_id"]
        q_rows = sorted(by_qid[qid], key=lambda r: r["pilot_rank"])
        h_rels = [r["human_score"] for r in q_rows]
        l_rels = [r["llm_score"] for r in q_rows]
        h_dcg, h_idcg, h_ndcg = compute_ndcg_at_k(h_rels, k=len(q_rows))
        l_dcg, l_idcg, l_ndcg = compute_ndcg_at_k(l_rels, k=len(q_rows))
        q_exact = sum(1 for r in q_rows if r["human_score"] == r["llm_score"])

        per_question.append(
            {
                "question_id": qid,
                "doc": q_rows[0]["doc"],
                "category": q_rows[0]["category"],
                "question": q_rows[0]["question"],
                "v1_disagreement_count": q_rows[0]["v1_disagreement_count"],
                "exact_agreement": round(q_exact / len(q_rows), 4),
                "human_scores_by_rank": h_rels,
                "llm_scores_by_rank": l_rels,
                "human_dcg_at_3": round(h_dcg, 4),
                "human_idcg_at_3": round(h_idcg, 4),
                "human_ndcg_at_3": round(h_ndcg, 4) if h_ndcg is not None else None,
                "human_all_zero": h_ndcg is None,
                "llm_dcg_at_3": round(l_dcg, 4),
                "llm_idcg_at_3": round(l_idcg, 4),
                "llm_ndcg_at_3": round(l_ndcg, 4) if l_ndcg is not None else None,
                "llm_all_zero": l_ndcg is None,
                "passages": [
                    {
                        "review_id": r["review_id"],
                        "pilot_rank": r["pilot_rank"],
                        "original_rank": r["original_rank"],
                        "chunk_id": r["chunk_id"],
                        "human_score": r["human_score"],
                        "llm_score": r["llm_score"],
                        "score_delta": r["llm_score"] - r["human_score"],
                        "exact_match": r["human_score"] == r["llm_score"],
                        "human_flagged": r["human_flagged"],
                    }
                    for r in q_rows
                ],
            }
        )

    # Detailed disagreement report.
    disagreements: list[dict[str, Any]] = []
    for row in aligned:
        delta = row["llm_score"] - row["human_score"]
        if delta != 0:
            disagreements.append(
                {
                    "review_id": row["review_id"],
                    "question_id": row["question_id"],
                    "doc": row["doc"],
                    "category": row["category"],
                    "pilot_rank": row["pilot_rank"],
                    "original_rank": row["original_rank"],
                    "chunk_id": row["chunk_id"],
                    "question": row["question"],
                    "evidence": row["evidence"],
                    "human_score": row["human_score"],
                    "llm_score": row["llm_score"],
                    "score_delta": delta,
                    "severity": "extreme" if abs(delta) == 2 else "adjacent",
                    "human_flagged": row["human_flagged"],
                    "human_notes": row["human_notes"],
                    "llm_rationale": row["llm_rationale"],
                    "llm_supporting_evidence": row["llm_supporting_evidence"],
                }
            )

    adjacent_count = sum(1 for d in disagreements if d["severity"] == "adjacent")
    extreme_count = sum(1 for d in disagreements if d["severity"] == "extreme")
    llm_higher = sum(1 for d in disagreements if d["score_delta"] > 0)
    human_higher = sum(1 for d in disagreements if d["score_delta"] < 0)

    docs = sorted({row["doc"] for row in aligned})
    by_doc: dict[str, Any] = {}
    for doc in docs:
        d_rows = [row for row in aligned if row["doc"] == doc]
        dh = [r["human_score"] for r in d_rows]
        dl = [r["llm_score"] for r in d_rows]
        dq = [q for q in per_question if q["doc"] == doc]
        by_doc[doc] = {
            "item_count": len(d_rows),
            "exact_rating_agreement": round(
                sum(1 for h, l in zip(dh, dl, strict=True) if h == l) / len(d_rows), 4
            ),
            "linearly_weighted_cohens_kappa": round(
                compute_linearly_weighted_cohens_kappa(dh, dl), 4
            ),
            "confusion_matrix_3x3": compute_confusion_matrix_3x3(dh, dl),
            "human_distribution": _rating_distribution(dh),
            "llm_distribution": _rating_distribution(dl),
            "human_ndcg_at_3": _summarize_ndcg_group(dq, prefix="human"),
            "llm_ndcg_at_3": _summarize_ndcg_group(dq, prefix="llm"),
        }

    return {
        "pilot_version": pilot_dataset.get("pilot_version", V2_PILOT_VERSION),
        "created_at": datetime.now(UTC).isoformat(),
        "retrieval_config": pilot_dataset.get("retrieval_config"),
        "provider": llm_judgments.get("provider", DEFAULT_V2_PROVIDER),
        "judge_model": llm_judgments.get("judge_model"),
        "model_version": llm_judgments.get("model_version") or llm_judgments.get("judge_model"),
        "prompt_version": llm_judgments.get("prompt_version"),
        "generation_settings": llm_judgments.get("generation_settings"),
        "question_count": len(per_question),
        "item_count": n,
        "ndcg_methodology": {
            "gain_formula": "2^score - 1 (0->0, 1->1, 2->3)",
            "discount_formula": "log2(rank + 1) for 1-indexed rank in {1, 2, 3}",
            "ideal_ranking_scope": (
                "Ideal ranking (IDCG@3) is limited strictly to the three judged passages "
                "retrieved for each question (pool-limited IDCG@3), not the full corpus."
            ),
            "all_zero_handling": (
                "Questions where all three judged passages score 0 have IDCG@3 = 0 and are "
                "reported separately; both mean_ndcg_at_3_excluding_all_zero and "
                "mean_ndcg_at_3_all_zero_as_zero are provided."
            ),
        },
        "overall": {
            "item_count": n,
            "exact_rating_agreement": exact_agreement,
            "linearly_weighted_cohens_kappa": linear_kappa,
            "mean_absolute_rating_difference": round(
                sum(abs(l - h) for h, l in zip(human_scores, llm_scores, strict=True)) / n, 4
            ),
            "confusion_matrix_3x3": {
                "labels": [0, 1, 2],
                "rows_axis": "human",
                "cols_axis": "llm",
                "matrix": cm,
                "by_label": {
                    str(h): {str(l): cm[h][l] for l in range(3)} for h in range(3)
                },
            },
            "rating_distributions": {
                "human": _rating_distribution(human_scores),
                "llm": _rating_distribution(llm_scores),
            },
            "ndcg_at_3": {
                "human": _summarize_ndcg_group(per_question, prefix="human"),
                "llm": _summarize_ndcg_group(per_question, prefix="llm"),
            },
        },
        "by_doc": by_doc,
        "per_question": per_question,
        "disagreement_summary": {
            "total": len(disagreements),
            "adjacent": adjacent_count,
            "extreme": extreme_count,
            "llm_higher": llm_higher,
            "human_higher": human_higher,
        },
        "disagreements": disagreements,
    }


def compute_pairwise_rating_comparison(
    scores_a: Sequence[int],
    scores_b: Sequence[int],
    *,
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    """Compute full pairwise calibration metrics between two ordinal 0/1/2 raters."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty sequences of equal length")

    n = len(scores_a)
    cm = compute_confusion_matrix_3x3(scores_a, scores_b)
    exact_matches = sum(1 for a, b in zip(scores_a, scores_b, strict=True) if a == b)
    diffs = [b - a for a, b in zip(scores_a, scores_b, strict=True)]
    abs_diffs = [abs(d) for d in diffs]
    mae = sum(abs_diffs) / n
    mean_signed = sum(diffs) / n
    b_higher = sum(1 for d in diffs if d > 0)
    a_higher = sum(1 for d in diffs if d < 0)
    adjacent = sum(1 for d in abs_diffs if d == 1)
    extreme = sum(1 for d in abs_diffs if d == 2)

    if math.isclose(mean_signed, 0.0, abs_tol=1e-9):
        bias_direction = "balanced"
    elif mean_signed > 0:
        bias_direction = f"{name_b}_higher"
    else:
        bias_direction = f"{name_a}_higher"

    return {
        "item_count": n,
        "exact_rating_agreement": round(exact_matches / n, 4),
        "linearly_weighted_cohens_kappa": round(
            compute_linearly_weighted_cohens_kappa(scores_a, scores_b), 4
        ),
        "mean_absolute_rating_difference": round(mae, 4),
        "confusion_matrix_3x3": {
            "labels": [0, 1, 2],
            "rows_axis": name_a,
            "cols_axis": name_b,
            "matrix": cm,
            "by_label": {
                str(a): {str(b): cm[a][b] for b in range(3)} for a in range(3)
            },
        },
        "rating_distributions": {
            name_a: _rating_distribution(scores_a),
            name_b: _rating_distribution(scores_b),
        },
        "directional_grading_bias": {
            "signed_convention": f"{name_b} - {name_a}",
            "mean_signed_difference": round(mean_signed, 4),
            f"{name_b}_higher_count": b_higher,
            f"{name_a}_higher_count": a_higher,
            "tied_count": exact_matches,
            "direction": bias_direction,
        },
        "disagreement_counts": {
            "total": n - exact_matches,
            "adjacent": adjacent,
            "extreme_0_vs_2": extreme,
        },
        "extreme_disagreement_count": extreme,
    }


def compare_v2_three_way(
    *,
    pilot_dataset: dict[str, Any],
    human_completed: dict[str, Any],
    gpt_judgments: dict[str, Any],
    gemini_judgments: dict[str, Any],
) -> dict[str, Any]:
    """Generate consolidated three-way calibration report: Human (AI-assisted) vs GPT-4.1 vs Gemini."""
    canonical_items = pilot_dataset["items"]
    validate_v2_ready_for_comparison(human_completed, expected_item_count=len(canonical_items))

    human_by_id = {item["review_id"]: item for item in human_completed["items"]}
    gpt_map = gpt_judgments.get("judgments")
    gemini_map = gemini_judgments.get("judgments")
    if not isinstance(gpt_map, dict):
        raise ValueError("GPT judgments payload must contain a 'judgments' mapping")
    if not isinstance(gemini_map, dict):
        raise ValueError("Gemini judgments payload must contain a 'judgments' mapping")

    aligned: list[dict[str, Any]] = []
    for base in canonical_items:
        rid = base["review_id"]
        if rid not in human_by_id:
            raise ValueError(f"Human annotations missing item {rid!r}")
        if rid not in gpt_map:
            raise ValueError(f"GPT judgments missing item {rid!r}")
        if rid not in gemini_map:
            raise ValueError(f"Gemini judgments missing item {rid!r}")

        h_item = human_by_id[rid]
        g_item = gpt_map[rid]
        m_item = gemini_map[rid]
        for label, entry in (("human", h_item), ("gpt", g_item), ("gemini", m_item)):
            if entry.get("chunk_id") != base["chunk_id"]:
                raise ValueError(f"Chunk mismatch between {label} and pilot dataset on {rid!r}")

        h_score = h_item["human_score"]
        g_score = g_item["score"]
        m_score = m_item["score"]
        for label, sc in (("human", h_score), ("gpt", g_score), ("gemini", m_score)):
            if type(sc) is not int or sc not in V2_VALID_SCORES:
                raise ValueError(f"Invalid {label} score {sc!r} on {rid!r}")

        aligned.append(
            {
                "review_id": rid,
                "question_id": base["question_id"],
                "doc": base["doc"],
                "category": base["category"],
                "question": base["question"],
                "evidence": base["evidence"],
                "v1_disagreement_count": int(base.get("v1_disagreement_count", 0)),
                "pilot_rank": int(base["pilot_rank"]),
                "original_rank": int(base["original_rank"]),
                "chunk_id": base["chunk_id"],
                "human_score": h_score,
                "gpt_score": g_score,
                "gemini_score": m_score,
                "human_flagged": bool(h_item.get("human_uncertain", False)),
                "human_notes": str(h_item.get("human_notes") or ""),
                "gpt_rationale": str(g_item.get("rationale") or ""),
                "gpt_supporting_evidence": list(g_item.get("supporting_evidence") or []),
                "gemini_rationale": str(m_item.get("rationale") or ""),
                "gemini_supporting_evidence": list(m_item.get("supporting_evidence") or []),
            }
        )

    h_scores = [r["human_score"] for r in aligned]
    g_scores = [r["gpt_score"] for r in aligned]
    m_scores = [r["gemini_score"] for r in aligned]

    human_vs_gpt = compute_pairwise_rating_comparison(
        h_scores, g_scores, name_a="human_ai_assisted", name_b="gpt"
    )
    human_vs_gemini = compute_pairwise_rating_comparison(
        h_scores, m_scores, name_a="human_ai_assisted", name_b="gemini"
    )
    gpt_vs_gemini = compute_pairwise_rating_comparison(
        g_scores, m_scores, name_a="gpt", name_b="gemini"
    )

    by_qid: dict[str, list[dict[str, Any]]] = {}
    for row in aligned:
        by_qid.setdefault(row["question_id"], []).append(row)

    per_question: list[dict[str, Any]] = []
    for q_meta in pilot_dataset.get("questions", []):
        qid = q_meta["question_id"]
        q_rows = sorted(by_qid[qid], key=lambda r: r["pilot_rank"])
        qh = [r["human_score"] for r in q_rows]
        qg = [r["gpt_score"] for r in q_rows]
        qm = [r["gemini_score"] for r in q_rows]

        h_dcg, h_idcg, h_ndcg = compute_ndcg_at_k(qh, k=len(q_rows))
        g_dcg, g_idcg, g_ndcg = compute_ndcg_at_k(qg, k=len(q_rows))
        m_dcg, m_idcg, m_ndcg = compute_ndcg_at_k(qm, k=len(q_rows))

        per_question.append(
            {
                "question_id": qid,
                "doc": q_rows[0]["doc"],
                "category": q_rows[0]["category"],
                "question": q_rows[0]["question"],
                "v1_disagreement_count": q_rows[0]["v1_disagreement_count"],
                "human_scores_by_rank": qh,
                "gpt_scores_by_rank": qg,
                "gemini_scores_by_rank": qm,
                "human_dcg_at_3": round(h_dcg, 4),
                "human_idcg_at_3": round(h_idcg, 4),
                "human_ndcg_at_3": round(h_ndcg, 4) if h_ndcg is not None else None,
                "human_all_zero": h_ndcg is None,
                "gpt_dcg_at_3": round(g_dcg, 4),
                "gpt_idcg_at_3": round(g_idcg, 4),
                "gpt_ndcg_at_3": round(g_ndcg, 4) if g_ndcg is not None else None,
                "gpt_all_zero": g_ndcg is None,
                "gemini_dcg_at_3": round(m_dcg, 4),
                "gemini_idcg_at_3": round(m_idcg, 4),
                "gemini_ndcg_at_3": round(m_ndcg, 4) if m_ndcg is not None else None,
                "gemini_all_zero": m_ndcg is None,
                "disagreement_counts": {
                    "human_vs_gpt": sum(1 for r in q_rows if r["human_score"] != r["gpt_score"]),
                    "human_vs_gemini": sum(1 for r in q_rows if r["human_score"] != r["gemini_score"]),
                    "gpt_vs_gemini": sum(1 for r in q_rows if r["gpt_score"] != r["gemini_score"]),
                    "models_agree_differ_from_human": sum(
                        1
                        for r in q_rows
                        if r["gpt_score"] == r["gemini_score"]
                        and r["gpt_score"] != r["human_score"]
                    ),
                    "all_three_disagree": sum(
                        1
                        for r in q_rows
                        if len({r["human_score"], r["gpt_score"], r["gemini_score"]}) == 3
                    ),
                },
                "passages": [
                    {
                        "review_id": r["review_id"],
                        "pilot_rank": r["pilot_rank"],
                        "original_rank": r["original_rank"],
                        "chunk_id": r["chunk_id"],
                        "human_score": r["human_score"],
                        "gpt_score": r["gpt_score"],
                        "gemini_score": r["gemini_score"],
                        "unanimous": r["human_score"] == r["gpt_score"] == r["gemini_score"],
                        "models_agree_differ_from_human": (
                            r["gpt_score"] == r["gemini_score"]
                            and r["gpt_score"] != r["human_score"]
                        ),
                        "all_three_disagree": (
                            len({r["human_score"], r["gpt_score"], r["gemini_score"]}) == 3
                        ),
                        "human_flagged": r["human_flagged"],
                    }
                    for r in q_rows
                ],
            }
        )

    def _slice_item(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "review_id": r["review_id"],
            "question_id": r["question_id"],
            "doc": r["doc"],
            "category": r["category"],
            "pilot_rank": r["pilot_rank"],
            "original_rank": r["original_rank"],
            "chunk_id": r["chunk_id"],
            "question": r["question"],
            "evidence": r["evidence"],
            "human_score": r["human_score"],
            "gpt_score": r["gpt_score"],
            "gemini_score": r["gemini_score"],
            "human_flagged": r["human_flagged"],
            "human_notes": r["human_notes"],
            "gpt_rationale": r["gpt_rationale"],
            "gemini_rationale": r["gemini_rationale"],
        }

    models_agree_differ_from_human = [
        _slice_item(r)
        for r in aligned
        if r["gpt_score"] == r["gemini_score"] and r["gpt_score"] != r["human_score"]
    ]
    all_three_disagree = [
        _slice_item(r)
        for r in aligned
        if len({r["human_score"], r["gpt_score"], r["gemini_score"]}) == 3
    ]

    return {
        "pilot_version": pilot_dataset.get("pilot_version", V2_PILOT_VERSION),
        "created_at": datetime.now(UTC).isoformat(),
        "retrieval_config": pilot_dataset.get("retrieval_config"),
        "question_count": len(per_question),
        "item_count": len(aligned),
        "reviewers": {
            "human_ai_assisted": {
                "label": "Human (AI-assisted)",
                "ai_assisted": True,
                "completed_at": human_completed.get("completed_at"),
            },
            "gpt": {
                "label": f"OpenAI {gpt_judgments.get('judge_model') or DEFAULT_JUDGE_MODEL}",
                "provider": gpt_judgments.get("provider", "openai"),
                "model": gpt_judgments.get("judge_model") or DEFAULT_JUDGE_MODEL,
                "model_version": (
                    gpt_judgments.get("model_version")
                    or gpt_judgments.get("judge_model")
                    or DEFAULT_JUDGE_MODEL
                ),
                "prompt_version": gpt_judgments.get("prompt_version"),
                "generation_settings": gpt_judgments.get("generation_settings"),
            },
            "gemini": {
                "label": f"Google {gemini_judgments.get('judge_model') or DEFAULT_V2_GEMINI_MODEL}",
                "provider": gemini_judgments.get("provider", "gemini"),
                "model": gemini_judgments.get("judge_model") or DEFAULT_V2_GEMINI_MODEL,
                "model_version": (
                    gemini_judgments.get("model_version")
                    or gemini_judgments.get("judge_model")
                    or DEFAULT_V2_GEMINI_MODEL
                ),
                "prompt_version": gemini_judgments.get("prompt_version"),
                "generation_settings": gemini_judgments.get("generation_settings"),
            },
        },
        "ndcg_methodology": {
            "gain_formula": "2^score - 1 (0->0, 1->1, 2->3)",
            "discount_formula": "log2(rank + 1) for 1-indexed rank in {1, 2, 3}",
            "ideal_ranking_scope": (
                "Ideal ranking (IDCG@3) is limited strictly to the three judged passages "
                "retrieved for each question (pool-limited IDCG@3), not the full corpus."
            ),
            "all_zero_handling": (
                "Questions where all three judged passages score 0 have IDCG@3 = 0 and are "
                "reported separately; both mean_ndcg_at_3_excluding_all_zero and "
                "mean_ndcg_at_3_all_zero_as_zero are provided."
            ),
        },
        "pairwise_comparisons": {
            "human_vs_gpt": human_vs_gpt,
            "human_vs_gemini": human_vs_gemini,
            "gpt_vs_gemini": gpt_vs_gemini,
        },
        "ndcg_at_3": {
            "human_ai_assisted": _summarize_ndcg_group(per_question, prefix="human"),
            "gpt": _summarize_ndcg_group(per_question, prefix="gpt"),
            "gemini": _summarize_ndcg_group(per_question, prefix="gemini"),
        },
        "special_disagreement_slices": {
            "models_agree_differ_from_human": {
                "count": len(models_agree_differ_from_human),
                "items": models_agree_differ_from_human,
            },
            "all_three_disagree": {
                "count": len(all_three_disagree),
                "items": all_three_disagree,
            },
        },
        "per_question_breakdown": per_question,
    }


def format_v2_three_way_report(report: dict[str, Any]) -> str:
    """Render a readable console summary of the three-way V2 cross-model comparison."""
    rev = report["reviewers"]
    pairs = report["pairwise_comparisons"]
    ndcg = report["ndcg_at_3"]
    slices = report["special_disagreement_slices"]

    def _fmt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "n/a"

    lines = [
        "=== AskAvatar V2 Three-Way Calibration Comparison ===",
        (
            f"Items: {report['item_count']} ({report['question_count']} questions) | "
            f"Retrieval config: {report.get('retrieval_config')}"
        ),
        (
            f"Reviewers: {rev['human_ai_assisted']['label']} | "
            f"{rev['gpt']['label']} ({rev['gpt']['model_version']}) | "
            f"{rev['gemini']['label']} ({rev['gemini']['model_version']})"
        ),
        "",
    ]

    pair_titles = (
        ("human_vs_gpt", "Human (AI-assisted) vs GPT-4.1"),
        ("human_vs_gemini", "Human (AI-assisted) vs Gemini"),
        ("gpt_vs_gemini", "GPT-4.1 vs Gemini"),
    )
    for key, title in pair_titles:
        p = pairs[key]
        bias = p["directional_grading_bias"]
        cm = p["confusion_matrix_3x3"]["matrix"]
        lines.extend(
            [
                f"--- {title} ---",
                (
                    f"  Exact agreement: {p['exact_rating_agreement']:.4f} | "
                    f"Linear Kappa: {p['linearly_weighted_cohens_kappa']:.4f} | "
                    f"MAE: {p['mean_absolute_rating_difference']:.4f}"
                ),
                (
                    f"  Directional bias ({bias['signed_convention']}): "
                    f"mean={bias['mean_signed_difference']:+.4f} ({bias['direction']}) | "
                    f"Extreme (0 vs 2): {p['extreme_disagreement_count']}"
                ),
                f"  3x3 Confusion (rows={p['confusion_matrix_3x3']['rows_axis']}, cols={p['confusion_matrix_3x3']['cols_axis']}): {cm}",
            ]
        )

    lines.extend(["", "nDCG@3 (pool-limited IDCG@3 over the 3 judged passages only):"])
    for key, label in (
        ("human_ai_assisted", "Human (AI-assisted)"),
        ("gpt", "GPT-4.1            "),
        ("gemini", "Gemini             "),
    ):
        g = ndcg[key]
        lines.append(
            f"  {label}: excl_all_zero={_fmt(g['mean_ndcg_at_3_excluding_all_zero'])}, "
            f"all_zero_as_0={_fmt(g['mean_ndcg_at_3_all_zero_as_zero'])}, "
            f"all_zero({g['all_zero_question_count']})={g['all_zero_questions']}"
        )

    lines.extend(
        [
            "",
            (
                f"Both models agree, differ from Human (AI-assisted): "
                f"{slices['models_agree_differ_from_human']['count']} / {report['item_count']}"
            ),
            (
                f"All three reviewers disagree (0, 1, 2):             "
                f"{slices['all_three_disagree']['count']} / {report['item_count']}"
            ),
        ]
    )
    return "\n".join(lines)


def format_v2_calibration_report(report: dict[str, Any]) -> str:
    """Render a readable console summary of the V2 graded-relevance calibration report."""
    ov = report["overall"]
    cm = ov["confusion_matrix_3x3"]["matrix"]
    h_dist = ov["rating_distributions"]["human"]["counts"]
    l_dist = ov["rating_distributions"]["llm"]["counts"]
    h_ndcg = ov["ndcg_at_3"]["human"]
    l_ndcg = ov["ndcg_at_3"]["llm"]
    dis = report["disagreement_summary"]

    def _fmt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "n/a"

    lines = [
        "=== AskAvatar V2 Graded-Relevance Pilot Calibration ===",
        (
            f"Items: {report['item_count']} ({report['question_count']} questions) | "
            f"Retrieval config: {report.get('retrieval_config')} | "
            f"Judge model: {report.get('judge_model')}"
        ),
        f"Exact rating agreement:           {ov['exact_rating_agreement']:.4f}",
        f"Linearly weighted Cohen's Kappa:  {ov['linearly_weighted_cohens_kappa']:.4f}",
        "",
        "3x3 Confusion Matrix (rows=Human, cols=LLM):",
        "            LLM=0  LLM=1  LLM=2",
        f"  Human=0   {cm[0][0]:5d}  {cm[0][1]:5d}  {cm[0][2]:5d}",
        f"  Human=1   {cm[1][0]:5d}  {cm[1][1]:5d}  {cm[1][2]:5d}",
        f"  Human=2   {cm[2][0]:5d}  {cm[2][1]:5d}  {cm[2][2]:5d}",
        "",
        f"Human distribution: 0={h_dist['0']}, 1={h_dist['1']}, 2={h_dist['2']}",
        f"LLM distribution:   0={l_dist['0']}, 1={l_dist['1']}, 2={l_dist['2']}",
        "",
        "nDCG@3 (pool-limited IDCG@3 over the 3 judged passages only):",
        (
            f"  Human: mean(excl. all-zero)={_fmt(h_ndcg['mean_ndcg_at_3_excluding_all_zero'])}, "
            f"mean(all-zero=0)={_fmt(h_ndcg['mean_ndcg_at_3_all_zero_as_zero'])}, "
            f"all-zero questions ({h_ndcg['all_zero_question_count']}): {h_ndcg['all_zero_questions']}"
        ),
        (
            f"  LLM:   mean(excl. all-zero)={_fmt(l_ndcg['mean_ndcg_at_3_excluding_all_zero'])}, "
            f"mean(all-zero=0)={_fmt(l_ndcg['mean_ndcg_at_3_all_zero_as_zero'])}, "
            f"all-zero questions ({l_ndcg['all_zero_question_count']}): {l_ndcg['all_zero_questions']}"
        ),
        "",
        (
            f"Disagreements: {dis['total']} / {report['item_count']} "
            f"(adjacent={dis['adjacent']}, extreme={dis['extreme']}, "
            f"LLM>Human={dis['llm_higher']}, Human>LLM={dis['human_higher']})"
        ),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for V2 pilot generation, multi-provider judging, and comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser(
        "generate",
        help="Deterministically generate the 10-question x top-3 unique passages V2 pilot dataset",
    )
    p_gen.add_argument(
        "--questions-file",
        type=Path,
        default=DEFAULT_EVAL_DIR / QUESTIONS_FILENAME,
    )
    p_gen.add_argument(
        "--raw-retrieval-file",
        type=Path,
        default=DEFAULT_EVAL_DIR / RAW_RETRIEVAL_FILENAME,
    )
    p_gen.add_argument(
        "--v1-calibration-file",
        type=Path,
        default=DEFAULT_V1_CALIBRATION_PATH,
    )
    p_gen.add_argument("--config", default=DEFAULT_V2_RETRIEVAL_CONFIG)
    p_gen.add_argument("--per-doc", type=int, default=DEFAULT_V2_QUESTIONS_PER_DOC)
    p_gen.add_argument("--top-k", type=int, default=DEFAULT_V2_TOP_K)
    p_gen.add_argument("--seed", type=int, default=DEFAULT_V2_SEED)
    p_gen.add_argument("--output-dir", type=Path, default=DEFAULT_V2_DIR)
    p_gen.add_argument("--overwrite", action="store_true")

    p_judge = sub.add_parser(
        "judge",
        help="Run V2 graded LLM judge (OpenAI GPT-4.1 default, or --provider gemini) on pilot_dataset.json",
    )
    p_judge.add_argument(
        "--provider",
        choices=SUPPORTED_V2_PROVIDERS,
        default=DEFAULT_V2_PROVIDER,
        help="LLM provider (default: openai)",
    )
    p_judge.add_argument(
        "--model",
        default=None,
        help=(
            f"Judge model ID (default: {DEFAULT_JUDGE_MODEL} for openai, "
            f"{DEFAULT_V2_GEMINI_MODEL} for gemini)"
        ),
    )
    p_judge.add_argument("--pilot-file", type=Path, default=DEFAULT_V2_PILOT_PATH)
    p_judge.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to provider-specific file under storage/eval/v2/)",
    )
    p_judge.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Cache JSON path (defaults to provider-specific cache under storage/eval/v2/)",
    )
    p_judge.add_argument("--workers", type=int, default=1)
    p_judge.add_argument("--dry-run", action="store_true")
    p_judge.add_argument("--refresh-cache", action="store_true")
    p_judge.add_argument("--overwrite", action="store_true")

    p_compare = sub.add_parser(
        "compare",
        help="Compute V2 Human–LLM calibration metrics, nDCG@3, and disagreement report",
    )
    p_compare.add_argument(
        "--provider",
        choices=SUPPORTED_V2_PROVIDERS,
        default=DEFAULT_V2_PROVIDER,
        help="LLM judge provider to compare against human annotations (default: openai)",
    )
    p_compare.add_argument("--pilot-file", type=Path, default=DEFAULT_V2_PILOT_PATH)
    p_compare.add_argument("--human-file", type=Path, default=DEFAULT_V2_HUMAN_COMPLETED_PATH)
    p_compare.add_argument(
        "--llm-file",
        type=Path,
        default=None,
        help="LLM judgments JSON path (defaults to provider-specific file under storage/eval/v2/)",
    )
    p_compare.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Report output JSON path (defaults to provider-specific report under storage/eval/v2/)",
    )
    p_compare.add_argument("--overwrite", action="store_true")

    p_three_way = sub.add_parser(
        "compare-models",
        help="Generate consolidated three-way report: Human (AI-assisted) vs GPT-4.1 vs Gemini",
    )
    p_three_way.add_argument("--pilot-file", type=Path, default=DEFAULT_V2_PILOT_PATH)
    p_three_way.add_argument("--human-file", type=Path, default=DEFAULT_V2_HUMAN_COMPLETED_PATH)
    p_three_way.add_argument("--gpt-file", type=Path, default=DEFAULT_V2_LLM_OUTPUT_PATH)
    p_three_way.add_argument("--gemini-file", type=Path, default=DEFAULT_V2_GEMINI_OUTPUT_PATH)
    p_three_way.add_argument("--output", type=Path, default=DEFAULT_V2_THREE_WAY_REPORT_PATH)
    p_three_way.add_argument("--overwrite", action="store_true")

    return parser


def _guard_protected_paths(provider: str, target_path: Path) -> None:
    """Prevent Gemini runs from accidentally overwriting GPT-4.1 or human annotation files."""
    resolved = target_path.expanduser().resolve()
    protected = {
        DEFAULT_V2_HUMAN_PROGRESS_PATH.resolve(),
        DEFAULT_V2_HUMAN_COMPLETED_PATH.resolve(),
        DEFAULT_V2_BLIND_PATH.resolve(),
    }
    if provider == "gemini":
        protected.update(
            {
                DEFAULT_V2_LLM_OUTPUT_PATH.resolve(),
                DEFAULT_V2_LLM_CACHE_PATH.resolve(),
                DEFAULT_V2_REPORT_PATH.resolve(),
            }
        )
    if resolved in protected:
        raise ValueError(
            f"Refusing to overwrite protected V2 file {target_path} during provider={provider!r} run."
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Run V2 pilot CLI subcommands."""
    load_dotenv_if_present()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "generate":
            out_dir = args.output_dir.expanduser()
            pilot_out = out_dir / DEFAULT_V2_PILOT_PATH.name
            blind_out = out_dir / DEFAULT_V2_BLIND_PATH.name
            manifest_out = out_dir / DEFAULT_V2_MANIFEST_PATH.name
            if not args.overwrite:
                for p in (pilot_out, blind_out, manifest_out):
                    if p.exists():
                        raise FileExistsError(
                            f"{p} already exists. Pass --overwrite to regenerate."
                        )

            questions = load_jsonl(args.questions_file.expanduser())
            raw_rows = load_jsonl(args.raw_retrieval_file.expanduser())
            v1_cal_path = args.v1_calibration_file.expanduser()
            v1_cal = (
                json.loads(v1_cal_path.read_text(encoding="utf-8"))
                if v1_cal_path.exists()
                else None
            )

            pilot_dataset, blind_sheet, manifest = build_v2_pilot_datasets(
                questions=questions,
                raw_retrieval_rows=raw_rows,
                v1_calibration=v1_cal,
                retrieval_config=args.config,
                per_doc=args.per_doc,
                top_k=args.top_k,
                seed=args.seed,
            )
            write_json_atomic(pilot_out, pilot_dataset)
            write_json_atomic(blind_out, blind_sheet)
            write_json_atomic(manifest_out, manifest)
            print(f"Generated V2 pilot dataset ({pilot_dataset['item_count']} items) in {out_dir}")
            print(
                f"Questions: {manifest['question_count']} | "
                f"by_doc={manifest['by_doc']} | by_category={manifest['by_category']} | "
                f"v1_disagreement_questions={manifest['v1_disagreement_question_count']}"
            )
            return

        if args.command == "judge":
            provider = args.provider
            provider_paths = resolve_v2_provider_paths(provider)
            out_path = (args.output or provider_paths["output"]).expanduser()
            cache_path = (args.cache_path or provider_paths["cache"]).expanduser()
            _guard_protected_paths(provider, out_path)
            _guard_protected_paths(provider, cache_path)

            pilot_path = args.pilot_file.expanduser()
            pilot_dataset = json.loads(pilot_path.read_text(encoding="utf-8"))
            if not args.dry_run and not args.overwrite and out_path.exists():
                raise FileExistsError(
                    f"{out_path} already exists. Pass --overwrite to replace."
                )

            payload, stats = judge_v2_pilot_dataset(
                pilot_dataset,
                provider=provider,
                model=args.model,
                cache_path=cache_path,
                dry_run=args.dry_run,
                refresh_cache=args.refresh_cache,
                max_workers=args.workers,
                progress_callback=lambda msg: print(msg, flush=True),
            )
            if not args.dry_run:
                write_json_atomic(out_path, payload)
                print(f"Saved hidden V2 {provider} judgments to {out_path}")
            print(format_v2_judge_summary(stats))
            if stats.failed_count > 0:
                parser.exit(
                    1,
                    f"Error: {stats.failed_count} V2 judgment(s) failed. "
                    "Re-run the same command to resume from cache.\n",
                )
            return

        if args.command == "compare":
            provider = args.provider
            provider_paths = resolve_v2_provider_paths(provider)
            llm_path = (args.llm_file or provider_paths["output"]).expanduser()
            out_path = (args.output or provider_paths["report"]).expanduser()
            _guard_protected_paths(provider, out_path)

            if not args.overwrite and out_path.exists():
                raise FileExistsError(
                    f"{out_path} already exists. Pass --overwrite to replace."
                )
            pilot_dataset = json.loads(args.pilot_file.expanduser().read_text(encoding="utf-8"))
            human_completed = json.loads(args.human_file.expanduser().read_text(encoding="utf-8"))
            llm_judgments = json.loads(llm_path.read_text(encoding="utf-8"))

            report = compare_v2_human_and_llm(
                pilot_dataset=pilot_dataset,
                human_completed=human_completed,
                llm_judgments=llm_judgments,
            )
            write_json_atomic(out_path, report)
            print(f"Saved V2 calibration report to {out_path}")
            print(format_v2_calibration_report(report))
            return

        if args.command == "compare-models":
            out_path = args.output.expanduser()
            _guard_protected_paths("gemini", out_path)
            if not args.overwrite and out_path.exists():
                raise FileExistsError(
                    f"{out_path} already exists. Pass --overwrite to replace."
                )
            pilot_dataset = json.loads(args.pilot_file.expanduser().read_text(encoding="utf-8"))
            human_completed = json.loads(args.human_file.expanduser().read_text(encoding="utf-8"))
            gpt_judgments = json.loads(args.gpt_file.expanduser().read_text(encoding="utf-8"))
            gemini_judgments = json.loads(args.gemini_file.expanduser().read_text(encoding="utf-8"))

            report = compare_v2_three_way(
                pilot_dataset=pilot_dataset,
                human_completed=human_completed,
                gpt_judgments=gpt_judgments,
                gemini_judgments=gemini_judgments,
            )
            write_json_atomic(out_path, report)
            print(f"Saved V2 three-way comparison report to {out_path}")
            print(format_v2_three_way_report(report))
            return
    except APIError as exc:
        parser.exit(1, f"Error: {format_openai_error(exc)}\n")
    except (FileExistsError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    except Exception as exc:
        try:
            from google.genai import errors as genai_errors

            if isinstance(exc, genai_errors.APIError):
                parser.exit(1, f"Error: {format_gemini_error(exc)}\n")
        except ImportError:
            pass
        raise


if __name__ == "__main__":
    main()
