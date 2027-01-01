"""LLM-as-a-Judge relevance evaluation and human-calibration pipeline.

Loads the configuration-blind review dataset (``storage/eval/blind_review_dataset.json``),
judges each positive-question ``(question, chunk)`` pair strictly from the original
source text, handles the six out-of-scope negative questions separately without
inferring abstention from retrieval alone, supports resumable atomic caching and
retries, builds an independent stratified 60-item human calibration sample, computes
Human-LLM agreement / Precision / Recall / F1 / Cohen's Kappa, and integrates directly
with ``app.evaluation`` / ``app.askavatar_eval.score``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import Any, TypedDict

from openai import APIError, OpenAI
import tiktoken

from app.cli import write_json
from app.embeddings import api_client, format_openai_error
from app.evaluation import (
    BLIND_REVIEW_FILENAME,
    DEFAULT_EVAL_DIR,
    JUDGED_FILENAME,
    RAW_RETRIEVAL_FILENAME,
    REPORT_FILENAME,
    assemble_judged_rows,
    format_evaluation_report,
    generate_evaluation_report,
    load_jsonl,
    save_jsonl,
)

DEFAULT_JUDGE_MODEL = "gpt-4.1"
JUDGE_PROMPT_VERSION = "v2"

DEFAULT_BLIND_PATH = DEFAULT_EVAL_DIR / BLIND_REVIEW_FILENAME
DEFAULT_JUDGED_BLIND_PATH = DEFAULT_EVAL_DIR / "blind_review_judged_llm.json"
DEFAULT_JUDGE_CACHE_PATH = DEFAULT_EVAL_DIR / "llm_judge_cache.json"
DEFAULT_HUMAN_SAMPLE_PATH = DEFAULT_EVAL_DIR / "human_review_sample_blind.json"
DEFAULT_HUMAN_KEY_PATH = DEFAULT_EVAL_DIR / "human_review_sample_key.json"
DEFAULT_CALIBRATION_REPORT_PATH = DEFAULT_EVAL_DIR / "human_llm_calibration.json"

DEFAULT_HUMAN_SAMPLE_SIZE = 60
DEFAULT_SAMPLE_SEED = 42
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_SECONDS = 1.0

# Concise JSON payload with short verbatim supporting quote(s) and reasoning averages
# ~85 output tokens; capping at 300 tokens avoids truncating multi-evidence quotes.
ESTIMATED_OUTPUT_TOKENS_PER_JUDGMENT = 85
MAX_COMPLETION_TOKENS = 300
CHAT_FRAMING_OVERHEAD_TOKENS = 25

# Reference OpenAI API pricing (USD per 1M input / output tokens) for cost reporting.
JUDGE_MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}

RELEVANCE_CLASSES: tuple[str, ...] = ("full", "partial", "none")

# Strip leading location hints ("45 ..." PDF page numbers or "§3.1 ..." NIST sections)
# from benchmark evidence strings so location metadata never enters semantic grading.
_EVIDENCE_LOCATION_PREFIX_RE = re.compile(r"^(?:§\d+(?:\.\d+)*|\d+)\s+")

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial retrieval relevance judge for a RAG evaluation benchmark.\n\n"
    "Determine whether the ORIGINAL CHUNK TEXT substantively entails each expected "
    "evidence claim for the given QUESTION.\n\n"
    "Strict entailment rules:\n"
    "1. Credit an evidence label ONLY when the original chunk text substantively entails "
    "the claim in the context of the question.\n"
    "2. Topical similarity alone is insufficient. Reject chunks that merely share keywords "
    "or discuss a related topic without stating the required evidence.\n"
    "3. Do NOT infer unsupported causal relationships, implications, or unstated facts "
    "beyond what the chunk explicitly supports.\n"
    "4. Accept paraphrases that faithfully preserve the original meaning of the claim.\n"
    "5. For multi-evidence questions, evaluate each evidence label independently; award "
    "only the specific label(s) substantiated by this chunk.\n"
    "6. Reject section/chapter headings, table-of-contents listings, and pointers/references "
    "that mention a topic without containing its substantive content.\n"
    "7. For EVERY awarded label in supported_labels, include an exact short verbatim quote "
    "copied directly from ORIGINAL CHUNK TEXT in supporting_quotes. When supported_labels "
    "is empty, supporting_quotes must be [].\n"
    "8. Set relevance strictly from supported_labels vs expected labels:\n"
    "   - 'full': ALL expected evidence labels are supported.\n"
    "   - 'partial': SOME (at least one, but not all) expected evidence labels are supported.\n"
    "   - 'none': NO expected evidence labels are supported (supported_labels must be []).\n"
    "9. Keep reasoning concise (1-2 sentences) and grounded strictly in the chunk text.\n"
    "10. Return ONLY valid JSON matching the required schema."
)

def build_judgment_json_schema(valid_labels: set[str]) -> dict[str, Any]:
    """Build a per-question strict JSON schema constraining labels to ``valid_labels``.

    Constraining both ``supported_labels`` and ``supporting_quotes[].label`` via JSON
    Schema ``enum`` guarantees at decode time that the model emits exact label keys
    (e.g. ``"a"``, ``"b"``) rather than echoing claim descriptions.
    """
    sorted_labels = sorted(valid_labels)
    label_schema: dict[str, Any] = {"type": "string", "enum": sorted_labels}
    # For single-evidence questions, "partial" is mathematically impossible under Rule 8.
    relevance_enum = ["full", "none"] if len(sorted_labels) == 1 else ["full", "partial", "none"]
    return {
        "name": "relevance_judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "supported_labels": {
                    "type": "array",
                    "items": label_schema,
                },
                "supporting_quotes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": label_schema,
                            "quote": {"type": "string"},
                        },
                        "required": ["label", "quote"],
                        "additionalProperties": False,
                    },
                },
                "relevance": {
                    "type": "string",
                    "enum": relevance_enum,
                },
                "reasoning": {
                    "type": "string",
                },
            },
            "required": ["supported_labels", "supporting_quotes", "relevance", "reasoning"],
            "additionalProperties": False,
        },
    }


class SupportingQuote(TypedDict):
    """Exact verbatim supporting excerpt from the original chunk for one awarded label."""

    label: str
    quote: str


class JudgmentPayload(TypedDict):
    """Structured judgment returned by the LLM judge for one (question, chunk) pair."""

    supported_labels: list[str]
    supporting_quotes: list[SupportingQuote]
    relevance: str
    reasoning: str


class JudgeCacheEntry(TypedDict):
    """Cached per-pair judgment with invalidation key, verified quotes, and token usage."""

    cache_key: str
    supported_labels: list[str]
    supporting_quotes: list[SupportingQuote]
    relevance: str
    reasoning: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    updated_at: str


@dataclass(frozen=True)
class JudgeRunStats:
    """Observability metrics for LLM-as-a-Judge execution or dry-run estimation."""

    total_candidates: int
    positive_candidates: int
    out_of_scope_candidates: int
    target_candidates: int
    judged_count: int
    reused_count: int
    out_of_scope_skipped: int
    failed_count: int
    relevance_counts: dict[str, int]
    input_tokens: int
    output_tokens: int
    estimated_input_cost_usd: float | None
    estimated_output_cost_usd: float | None
    estimated_total_cost_usd: float | None
    elapsed_seconds: float
    model: str
    prompt_version: str
    dry_run: bool


# Injectable callback for offline testing:
# (model, system_prompt, user_message, review_id) -> (payload_dict, input_tokens, output_tokens)
JudgeCallable = Callable[[str, str, str, str], tuple[dict[str, Any], int, int]]


# ---------------------------------------------------------------------------
# 1. Prompting, Validation, Pricing, and Caching Helpers
# ---------------------------------------------------------------------------


def _get_token_encoder(model: str) -> tiktoken.Encoding | None:
    """Resolve a local tiktoken encoder, falling back cleanly when offline."""
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        pass
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_tokens(text: str, encoder: tiktoken.Encoding | None = None) -> int:
    """Count tokens using tiktoken when locally cached, else a deterministic char heuristic."""
    if not text:
        return 0
    if encoder is not None:
        return len(encoder.encode_ordinary(text))
    return max(1, math.ceil(len(text) / 4))


def estimate_judge_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, float | None, float | None]:
    """Compute estimated USD cost for ``(input_tokens, output_tokens)`` for known models."""
    pricing = JUDGE_MODEL_PRICING_PER_MILLION.get(model)
    if pricing is None:
        return None, None, None
    in_rate, out_rate = pricing
    in_cost = (input_tokens / 1_000_000) * in_rate
    out_cost = (output_tokens / 1_000_000) * out_rate
    return in_cost, out_cost, in_cost + out_cost


def parse_evidence_claim(raw_evidence: str) -> str:
    """Strip leading PDF page numbers or NIST section references from an evidence label.

    Location prefixes (e.g. ``"45 dimensions of well-being"`` or ``"§3.1 update profile"``)
    are reference starting points, not semantic grading criteria. Keeping them out of
    the judge prompt prevents misreading page numbers as counts or requiring exact pages.
    """
    cleaned = _EVIDENCE_LOCATION_PREFIX_RE.sub("", raw_evidence.strip(), count=1).strip()
    return cleaned if cleaned else raw_evidence.strip()


def build_rubric_text(question_record: dict[str, Any], rubric: dict[str, Any]) -> str:
    """Assemble strictly semantic grading rules without page/section location criteria."""
    lines: list[str] = []
    for rule in rubric.get("general_rules", []):
        lines.append(f"- {rule}")
    lines.append(
        "- Judge solely on semantic entailment from the original chunk text; "
        "do not use page numbers or section identifiers as grading criteria."
    )
    return "\n".join(lines)


def build_judge_user_message(
    question_record: dict[str, Any],
    candidate: dict[str, Any],
    rubric: dict[str, Any],
) -> str:
    """Format strictly blind semantic evaluation input (no location or config metadata)."""
    evidence_lines = "\n".join(
        f'  Label "{label}": {parse_evidence_claim(desc)}'
        for label, desc in sorted(question_record["evidence"].items())
    )
    rubric_text = build_rubric_text(question_record, rubric)

    return (
        f"QUESTION:\n{question_record['question']}\n\n"
        f"EXPECTED EVIDENCE LABELS AND CLAIMS (use only the exact label keys in JSON output):\n"
        f"{evidence_lines}\n\n"
        f"GRADING RUBRIC:\n{rubric_text}\n\n"
        f"ORIGINAL CHUNK TEXT:\n{candidate['text']}"
    )


_TYPOGRAPHIC_TRANS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
_HYPHEN_WRAP_RE = re.compile(r"-\s*\r?\n\s*")
_ELLIPSIS_SPLIT_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")


def _normalize_for_quote_match(text: str, *, unwrap_hyphens: bool = False) -> str:
    """Normalize whitespace, typographic punctuation, and optionally PDF hyphen line wraps."""
    cleaned = _HYPHEN_WRAP_RE.sub("-", text) if unwrap_hyphens else text
    return " ".join(cleaned.translate(_TYPOGRAPHIC_TRANS).split())


def _ordered_segments_in_text(segments: Sequence[str], haystack: str) -> bool:
    """Return True iff every segment appears verbatim in ``haystack`` in order."""
    cursor = 0
    for seg in segments:
        idx = haystack.find(seg, cursor)
        if idx < 0:
            return False
        cursor = idx + len(seg)
    return True


def verify_quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Programmatically verify that a supporting quote exists verbatim in ``chunk_text``.

    Handles PDF line wrapping (including hyphenated wraps like ``self-\\nloathing``),
    smart/straight quote equivalence, and ellipsis-abbreviated verbatim spans
    (requiring every segment around ``...`` to appear verbatim in order) while
    strictly rejecting fabricated or paraphrased excerpts.
    """
    candidates_quote = [_normalize_for_quote_match(quote, unwrap_hyphens=True)]
    unwrapped = candidates_quote[0].strip("\"'").strip()
    if unwrapped and unwrapped != candidates_quote[0]:
        candidates_quote.append(unwrapped)

    chunk_variants = (
        _normalize_for_quote_match(chunk_text, unwrap_hyphens=False),
        _normalize_for_quote_match(chunk_text, unwrap_hyphens=True),
    )
    for q_norm in candidates_quote:
        if len(q_norm) < 3:
            continue
        if any(q_norm in variant for variant in chunk_variants):
            return True
        if "..." in q_norm or "…" in q_norm:
            segments = [seg.strip() for seg in _ELLIPSIS_SPLIT_RE.split(q_norm) if seg.strip()]
            if len(segments) >= 2 and all(len(seg) >= 3 for seg in segments):
                if any(_ordered_segments_in_text(segments, variant) for variant in chunk_variants):
                    return True
    return False


def compute_judge_cache_key(
    *,
    question_id: str,
    user_message: str,
    model: str,
    prompt_version: str = JUDGE_PROMPT_VERSION,
    system_prompt: str = JUDGE_SYSTEM_PROMPT,
) -> str:
    """Compute a deterministic SHA-256 key invalidating on prompt, model, or input changes."""
    prompt_digest = sha256(system_prompt.encode("utf-8")).hexdigest()
    payload = json.dumps(
        [prompt_version, prompt_digest, model, question_id, user_message],
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def validate_judgment_payload(
    raw: dict[str, Any],
    valid_labels: set[str],
    original_text: str | None = None,
) -> JudgmentPayload:
    """Validate structured judge JSON, relevance consistency, and verbatim supporting quotes."""
    if not isinstance(raw, dict):
        raise ValueError("Judge response must be a JSON object")

    raw_labels = raw.get("supported_labels")
    raw_quotes = raw.get("supporting_quotes")
    relevance = raw.get("relevance")
    reasoning = raw.get("reasoning")

    if not isinstance(raw_labels, list) or not all(isinstance(lbl, str) for lbl in raw_labels):
        raise ValueError("supported_labels must be a list of strings")
    labels = sorted(set(raw_labels))
    unknown = set(labels) - valid_labels
    if unknown:
        raise ValueError(f"Judge returned unknown evidence labels {sorted(unknown)} (valid: {sorted(valid_labels)})")

    if not isinstance(raw_quotes, list):
        raise ValueError("supporting_quotes must be a list of {label, quote} objects")

    verified_quotes: list[SupportingQuote] = []
    seen_quote_labels: set[str] = set()
    for item in raw_quotes:
        if not isinstance(item, dict):
            raise ValueError("Each supporting_quotes entry must be a JSON object")
        q_label = item.get("label")
        q_text = item.get("quote")
        if not isinstance(q_label, str) or q_label not in labels:
            raise ValueError(
                f"supporting_quotes label {q_label!r} must belong to supported_labels={labels}"
            )
        if not isinstance(q_text, str) or not q_text.strip():
            raise ValueError(f"supporting_quotes for label {q_label!r} requires a nonblank quote")
        if original_text is not None and not verify_quote_in_chunk(q_text, original_text):
            raise ValueError(
                f"Supporting quote for label {q_label!r} was not found verbatim in original chunk text"
            )
        seen_quote_labels.add(q_label)
        verified_quotes.append({"label": q_label, "quote": " ".join(q_text.strip().split())})

    missing_quotes = set(labels) - seen_quote_labels
    if missing_quotes:
        raise ValueError(
            f"Missing supporting_quotes for awarded label(s) {sorted(missing_quotes)}"
        )

    if relevance not in RELEVANCE_CLASSES:
        raise ValueError(f"Invalid relevance class {relevance!r}; expected one of {RELEVANCE_CLASSES}")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("reasoning must be a nonblank string")

    # Enforce strict consistency between supported_labels and relevance class.
    if not labels:
        expected_relevance = "none"
    elif set(labels) == valid_labels:
        expected_relevance = "full"
    else:
        expected_relevance = "partial"

    if relevance != expected_relevance:
        raise ValueError(
            f"Inconsistent judgment: supported_labels={labels} implies "
            f"relevance={expected_relevance!r}, got {relevance!r}"
        )

    verified_quotes.sort(key=lambda entry: entry["label"])
    return {
        "supported_labels": labels,
        "supporting_quotes": verified_quotes,
        "relevance": relevance,
        "reasoning": " ".join(reasoning.strip().split()),
    }


def load_judge_cache(cache_path: Path) -> dict[str, JudgeCacheEntry]:
    """Load persisted per-pair judge cache if present; ignore legacy entries lacking quotes."""
    resolved = cache_path.expanduser()
    if not resolved.exists():
        return {}
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in judge cache {resolved}")
    valid: dict[str, JudgeCacheEntry] = {}
    for review_id, entry in data.items():
        if (
            isinstance(review_id, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("cache_key"), str)
            and isinstance(entry.get("supported_labels"), list)
            and isinstance(entry.get("supporting_quotes"), list)
            and entry.get("relevance") in RELEVANCE_CLASSES
            and isinstance(entry.get("reasoning"), str)
        ):
            valid[review_id] = entry  # type: ignore[assignment]
    return valid


def save_judge_cache_atomic(cache_path: Path, cache: dict[str, JudgeCacheEntry]) -> None:
    """Atomically persist the per-pair judge cache so interruptions never lose progress."""
    resolved = cache_path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cache, indent=2, ensure_ascii=False) + "\n"
    with TemporaryDirectory(prefix=".judge-cache-", dir=resolved.parent) as temp_dir:
        temp_file = Path(temp_dir) / resolved.name
        temp_file.write_text(payload, encoding="utf-8")
        temp_file.replace(resolved)


def request_llm_judgment(
    client: OpenAI,
    *,
    model: str,
    system_prompt: str,
    user_message: str,
    valid_labels: set[str],
) -> tuple[dict[str, Any], int, int]:
    """Call OpenAI Chat Completions with strict per-question JSON schema output."""
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=MAX_COMPLETION_TOKENS,
        response_format={
            "type": "json_schema",
            "json_schema": build_judgment_json_schema(valid_labels),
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
    return parsed, in_tok, out_tok


def _judge_pair_with_retries(
    *,
    review_id: str,
    model: str,
    system_prompt: str,
    user_message: str,
    valid_labels: set[str],
    original_text: str,
    max_retries: int,
    retry_base_seconds: float,
    client_holder: list[OpenAI | None],
    judge_fn: JudgeCallable | None,
) -> tuple[JudgmentPayload, int, int]:
    """Invoke the LLM judge with bounded exponential backoff retries on transient or quote errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            if judge_fn is not None:
                raw_payload, in_tok, out_tok = judge_fn(model, system_prompt, user_message, review_id)
            else:
                if client_holder[0] is None:
                    client_holder[0] = api_client()
                raw_payload, in_tok, out_tok = request_llm_judgment(
                    client_holder[0],
                    model=model,
                    system_prompt=system_prompt,
                    user_message=user_message,
                    valid_labels=valid_labels,
                )
            validated = validate_judgment_payload(
                raw_payload,
                valid_labels,
                original_text=original_text,
            )
            return validated, in_tok, out_tok
        except (APIError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < max_retries and retry_base_seconds > 0:
                sleep(retry_base_seconds * (2**attempt))
    assert last_error is not None
    raise last_error


# ---------------------------------------------------------------------------
# 2. Batch LLM Judgment Execution (Resumable, Blind, Negative-Safe)
# ---------------------------------------------------------------------------


def select_diverse_sample_review_ids(
    blind_dataset: dict[str, Any],
    *,
    sample_size: int = 10,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> list[str]:
    """Select a diverse set of positive-question ``review_id``s across docs and categories.

    Used for inspecting sample LLM judgments before committing to full execution.
    """
    buckets: dict[tuple[str, str], list[str]] = {}
    for q in blind_dataset["questions"]:
        if not q["evidence"]:
            continue
        key = (q["doc"], q["category"])
        for cand in q["candidates"]:
            buckets.setdefault(key, []).append(cand["review_id"])

    rng = random.Random(seed)
    ordered_keys = sorted(buckets.keys())
    for key in ordered_keys:
        rng.shuffle(buckets[key])

    selected: list[str] = []
    while len(selected) < sample_size:
        added_any = False
        for key in ordered_keys:
            if buckets[key] and len(selected) < sample_size:
                selected.append(buckets[key].pop())
                added_any = True
        if not added_any:
            break
    return selected


def judge_blind_dataset(
    blind_dataset: dict[str, Any],
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    prompt_version: str = JUDGE_PROMPT_VERSION,
    system_prompt: str = JUDGE_SYSTEM_PROMPT,
    cache_path: Path | None = None,
    review_ids: Sequence[str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    refresh_cache: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    max_workers: int = 1,
    judge_fn: JudgeCallable | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], JudgeRunStats]:
    """Judge configuration-blind ``(question, chunk)`` pairs without mutating input.

    Out-of-scope negative questions (``evidence == {}``) are handled separately:
    they receive deterministic ``supported_labels=[]``, ``relevance="none"``,
    consume zero judge API calls, and do NOT emit ``abstained`` (abstention
    requires an answer-generation decision, not retrieval alone).

    Returns:
        Tuple of ``(judged_dataset, evaluated_records, JudgeRunStats)``.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    started = perf_counter()
    rubric = blind_dataset.get("ground_truth_rubric", {})
    cache: dict[str, JudgeCacheEntry] = load_judge_cache(cache_path) if cache_path is not None else {}
    encoder = _get_token_encoder(model) if dry_run else None
    sys_prompt_tokens = estimate_tokens(system_prompt, encoder) if dry_run else 0

    requested_ids = set(review_ids) if review_ids is not None else None
    # Verify all explicitly requested review_ids exist.
    if requested_ids is not None:
        all_ids = {
            cand["review_id"]
            for q in blind_dataset["questions"]
            for cand in q["candidates"]
        }
        missing_ids = requested_ids - all_ids
        if missing_ids:
            raise ValueError(f"Unknown review_id(s): {sorted(missing_ids)[:3]}")

    total_candidates = 0
    positive_candidates = 0
    out_of_scope_candidates = 0
    target_candidates = 0
    judged_count = 0
    reused_count = 0
    out_of_scope_skipped = 0
    failed_count = 0
    total_in_tokens = 0
    total_out_tokens = 0
    rel_counter: Counter[str] = Counter()

    evaluated_records: list[dict[str, Any]] = []
    output_questions: list[dict[str, Any]] = []
    positive_processed = 0
    client_holder: list[OpenAI | None] = [None]

    # When running concurrently, pre-execute all uncached positive API calls in a bounded
    # thread pool (persisting cache atomically from the main thread) before assembling
    # deterministic output in original dataset order.
    concurrent_results: dict[str, tuple[JudgmentPayload, int, int]] = {}
    concurrent_failures: set[str] = set()

    try:
        if max_workers > 1 and not dry_run:
            pending_work: list[tuple[str, str, set[str], str, str, str]] = []
            seen_pos = 0
            for q in blind_dataset["questions"]:
                valid_labels = set(q["evidence"].keys())
                if not valid_labels:
                    continue
                for cand in q["candidates"]:
                    review_id = cand["review_id"]
                    if requested_ids is not None and review_id not in requested_ids:
                        continue
                    if limit is not None and seen_pos >= limit:
                        continue
                    seen_pos += 1
                    user_message = build_judge_user_message(q, cand, rubric)
                    cache_key = compute_judge_cache_key(
                        question_id=q["id"],
                        user_message=user_message,
                        model=model,
                        prompt_version=prompt_version,
                        system_prompt=system_prompt,
                    )
                    cached = None if refresh_cache else cache.get(review_id)
                    if cached is not None and cached["cache_key"] == cache_key:
                        continue
                    pending_work.append(
                        (review_id, q["id"], valid_labels, user_message, cand["text"], cache_key)
                    )

            if pending_work:
                if judge_fn is None and client_holder[0] is None:
                    client_holder[0] = api_client()
                completed_since_flush = 0
                completed_total = 0
                total_pending = len(pending_work)
                try:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        future_map = {
                            pool.submit(
                                _judge_pair_with_retries,
                                review_id=rid,
                                model=model,
                                system_prompt=system_prompt,
                                user_message=u_msg,
                                valid_labels=v_labels,
                                original_text=orig_txt,
                                max_retries=max_retries,
                                retry_base_seconds=retry_base_seconds,
                                client_holder=client_holder,
                                judge_fn=judge_fn,
                            ): (rid, qid, c_key)
                            for rid, qid, v_labels, u_msg, orig_txt, c_key in pending_work
                        }
                        for future in as_completed(future_map):
                            rid, qid, c_key = future_map[future]
                            completed_total += 1
                            try:
                                payload, in_tok, out_tok = future.result()
                            except APIError as exc:
                                concurrent_failures.add(rid)
                                print(
                                    f"Warning: failed judging {rid} ({qid}): {format_openai_error(exc)}",
                                    flush=True,
                                )
                            except Exception as exc:
                                concurrent_failures.add(rid)
                                print(f"Warning: failed judging {rid} ({qid}): {exc}", flush=True)
                            else:
                                concurrent_results[rid] = (payload, in_tok, out_tok)
                                cache[rid] = {
                                    "cache_key": c_key,
                                    "supported_labels": payload["supported_labels"],
                                    "supporting_quotes": payload["supporting_quotes"],
                                    "relevance": payload["relevance"],
                                    "reasoning": payload["reasoning"],
                                    "model": model,
                                    "prompt_version": prompt_version,
                                    "input_tokens": in_tok,
                                    "output_tokens": out_tok,
                                    "updated_at": datetime.now(UTC).isoformat(),
                                }
                                completed_since_flush += 1
                                if cache_path is not None and completed_since_flush >= 10:
                                    save_judge_cache_atomic(cache_path, cache)
                                    completed_since_flush = 0
                            if completed_total % 100 == 0 or completed_total == total_pending:
                                print(
                                    f"Progress: {completed_total}/{total_pending} API calls done "
                                    f"({len(concurrent_failures)} failed, {perf_counter() - started:.1f}s)",
                                    flush=True,
                                )
                finally:
                    if cache_path is not None and completed_since_flush > 0:
                        save_judge_cache_atomic(cache_path, cache)

        for q in blind_dataset["questions"]:
            qid = q["id"]
            valid_labels = set(q["evidence"].keys())
            is_negative = len(valid_labels) == 0
            out_candidates: list[dict[str, Any]] = []

            for cand in q["candidates"]:
                total_candidates += 1
                review_id = cand["review_id"]
                out_cand = dict(cand)

                if is_negative:
                    out_of_scope_candidates += 1
                    # Handle out-of-scope questions separately: no evidence labels can be
                    # credited, and abstention is never inferred from retrieval alone.
                    out_cand["supported_labels"] = []
                    out_cand["llm_relevance"] = "none"
                    out_cand["llm_reasoning"] = (
                        "Out-of-scope negative question; no valid evidence labels exist "
                        "and abstention is not inferred from retrieval alone."
                    )
                    out_cand["out_of_scope"] = True
                    out_of_scope_skipped += 1
                    out_candidates.append(out_cand)
                    continue

                positive_candidates += 1
                if requested_ids is not None and review_id not in requested_ids:
                    out_candidates.append(out_cand)
                    continue
                if limit is not None and positive_processed >= limit:
                    out_candidates.append(out_cand)
                    continue

                positive_processed += 1
                target_candidates += 1

                user_message = build_judge_user_message(q, cand, rubric)
                cache_key = compute_judge_cache_key(
                    question_id=qid,
                    user_message=user_message,
                    model=model,
                    prompt_version=prompt_version,
                    system_prompt=system_prompt,
                )

                if review_id in concurrent_failures:
                    failed_count += 1
                    out_candidates.append(out_cand)
                    continue

                if review_id in concurrent_results:
                    payload, in_tok, out_tok = concurrent_results[review_id]
                    judged_count += 1
                    total_in_tokens += in_tok
                    total_out_tokens += out_tok
                    rel_counter[payload["relevance"]] += 1

                    out_cand["supported_labels"] = payload["supported_labels"]
                    out_cand["llm_supporting_quotes"] = payload["supporting_quotes"]
                    out_cand["llm_relevance"] = payload["relevance"]
                    out_cand["llm_reasoning"] = payload["reasoning"]
                    out_candidates.append(out_cand)
                    evaluated_records.append(
                        {
                            "review_id": review_id,
                            "question_id": qid,
                            "doc": q["doc"],
                            "category": q["category"],
                            "question": q["question"],
                            "evidence": q["evidence"],
                            "rubric_note": q.get("rubric_note"),
                            "chunk_id": cand["chunk_id"],
                            "page_number": cand.get("page_number"),
                            "source_pages": cand.get("source_pages", []),
                            "text": cand["text"],
                            **payload,
                            "cached": False,
                        }
                    )
                    continue

                cached = None if refresh_cache else cache.get(review_id)
                if cached is not None and cached["cache_key"] == cache_key:
                    payload: JudgmentPayload = {
                        "supported_labels": list(cached["supported_labels"]),
                        "supporting_quotes": list(cached["supporting_quotes"]),
                        "relevance": cached["relevance"],
                        "reasoning": cached["reasoning"],
                    }
                    reused_count += 1
                    rel_counter[payload["relevance"]] += 1
                    out_cand["supported_labels"] = payload["supported_labels"]
                    out_cand["llm_supporting_quotes"] = payload["supporting_quotes"]
                    out_cand["llm_relevance"] = payload["relevance"]
                    out_cand["llm_reasoning"] = payload["reasoning"]
                    out_candidates.append(out_cand)
                    evaluated_records.append(
                        {
                            "review_id": review_id,
                            "question_id": qid,
                            "doc": q["doc"],
                            "category": q["category"],
                            "question": q["question"],
                            "evidence": q["evidence"],
                            "rubric_note": q.get("rubric_note"),
                            "chunk_id": cand["chunk_id"],
                            "page_number": cand.get("page_number"),
                            "source_pages": cand.get("source_pages", []),
                            "text": cand["text"],
                            **payload,
                            "cached": True,
                        }
                    )
                    continue

                if dry_run:
                    est_in = (
                        sys_prompt_tokens
                        + estimate_tokens(user_message, encoder)
                        + CHAT_FRAMING_OVERHEAD_TOKENS
                    )
                    total_in_tokens += est_in
                    total_out_tokens += ESTIMATED_OUTPUT_TOKENS_PER_JUDGMENT
                    judged_count += 1
                    out_candidates.append(out_cand)
                    continue

                try:
                    payload, in_tok, out_tok = _judge_pair_with_retries(
                        review_id=review_id,
                        model=model,
                        system_prompt=system_prompt,
                        user_message=user_message,
                        valid_labels=valid_labels,
                        original_text=cand["text"],
                        max_retries=max_retries,
                        retry_base_seconds=retry_base_seconds,
                        client_holder=client_holder,
                        judge_fn=judge_fn,
                    )
                except APIError as exc:
                    failed_count += 1
                    print(
                        f"Warning: failed judging {review_id} ({qid}): {format_openai_error(exc)}",
                        flush=True,
                    )
                    out_candidates.append(out_cand)
                    continue
                except Exception as exc:
                    failed_count += 1
                    print(f"Warning: failed judging {review_id} ({qid}): {exc}", flush=True)
                    out_candidates.append(out_cand)
                    continue

                judged_count += 1
                total_in_tokens += in_tok
                total_out_tokens += out_tok
                rel_counter[payload["relevance"]] += 1

                out_cand["supported_labels"] = payload["supported_labels"]
                out_cand["llm_supporting_quotes"] = payload["supporting_quotes"]
                out_cand["llm_relevance"] = payload["relevance"]
                out_cand["llm_reasoning"] = payload["reasoning"]
                out_candidates.append(out_cand)

                cache[review_id] = {
                    "cache_key": cache_key,
                    "supported_labels": payload["supported_labels"],
                    "supporting_quotes": payload["supporting_quotes"],
                    "relevance": payload["relevance"],
                    "reasoning": payload["reasoning"],
                    "model": model,
                    "prompt_version": prompt_version,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                if cache_path is not None:
                    save_judge_cache_atomic(cache_path, cache)

                evaluated_records.append(
                    {
                        "review_id": review_id,
                        "question_id": qid,
                        "doc": q["doc"],
                        "category": q["category"],
                        "question": q["question"],
                        "evidence": q["evidence"],
                        "rubric_note": q.get("rubric_note"),
                        "chunk_id": cand["chunk_id"],
                        "page_number": cand.get("page_number"),
                        "source_pages": cand.get("source_pages", []),
                        "text": cand["text"],
                        **payload,
                        "cached": False,
                    }
                )

            out_q = dict(q)
            out_q["candidates"] = out_candidates
            output_questions.append(out_q)
    finally:
        if client_holder[0] is not None:
            client_holder[0].close()

    in_cost, out_cost, total_cost = estimate_judge_cost_usd(
        model, total_in_tokens, total_out_tokens
    )
    relevance_counts = {cls: rel_counter[cls] for cls in RELEVANCE_CLASSES}
    stats = JudgeRunStats(
        total_candidates=total_candidates,
        positive_candidates=positive_candidates,
        out_of_scope_candidates=out_of_scope_candidates,
        target_candidates=target_candidates,
        judged_count=judged_count,
        reused_count=reused_count,
        out_of_scope_skipped=out_of_scope_skipped,
        failed_count=failed_count,
        relevance_counts=relevance_counts,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_input_cost_usd=in_cost,
        estimated_output_cost_usd=out_cost,
        estimated_total_cost_usd=total_cost,
        elapsed_seconds=perf_counter() - started,
        model=model,
        prompt_version=prompt_version,
        dry_run=dry_run,
    )

    judged_dataset = dict(blind_dataset)
    judged_dataset["judge_metadata"] = {
        "model": model,
        "prompt_version": prompt_version,
        "judged_at": datetime.now(UTC).isoformat(),
        "positive_judged": judged_count + reused_count,
        "out_of_scope_handled_separately": out_of_scope_skipped,
        "failed_count": failed_count,
        "relevance_counts": relevance_counts,
        "input_tokens": total_in_tokens,
        "output_tokens": total_out_tokens,
        "estimated_cost_usd": total_cost,
    }
    judged_dataset["questions"] = output_questions
    return judged_dataset, evaluated_records, stats


def format_judge_summary(stats: JudgeRunStats) -> str:
    """Format judge token counts, costs across reference models (on dry-run), and timing."""
    mode = "DRY RUN (no API calls made)" if stats.dry_run else "JUDGMENT COMPLETE"
    act_label = "Positive pairs planned for API" if stats.dry_run else "Positive pairs judged via API"
    tok_prefix = "Estimated" if stats.dry_run else "Actual"
    rel_str = ", ".join(f"{cls}={stats.relevance_counts[cls]}" for cls in RELEVANCE_CLASSES)

    lines = [
        f"=== LLM-as-a-Judge {mode} ===",
        f"Model: {stats.model} | Prompt version: {stats.prompt_version}",
        (
            f"Dataset pairs: {stats.total_candidates:,} total "
            f"({stats.positive_candidates:,} positive, "
            f"{stats.out_of_scope_candidates:,} out-of-scope negative handled separately)"
        ),
        f"Target positive pairs: {stats.target_candidates:,}",
        f"{act_label}: {stats.judged_count:,}",
        f"Reused from cache: {stats.reused_count:,}",
        f"Out-of-scope negative pairs skipped (0 API calls): {stats.out_of_scope_skipped:,}",
        f"Failures: {stats.failed_count:,}",
    ]
    if not stats.dry_run:
        lines.append(f"Relevance distribution (positive pairs): {rel_str}")
    lines.append(
        f"{tok_prefix} tokens (input / output / total): "
        f"{stats.input_tokens:,} / {stats.output_tokens:,} / "
        f"{stats.input_tokens + stats.output_tokens:,}"
    )
    if stats.estimated_total_cost_usd is not None:
        lines.append(
            f"Estimated API cost ({stats.model}): ${stats.estimated_total_cost_usd:.4f} USD "
            f"(input: ${stats.estimated_input_cost_usd:.4f}, "
            f"output: ${stats.estimated_output_cost_usd:.4f})"
        )
    if stats.dry_run:
        lines.append("Reference model cost comparison for these tokens:")
        for ref_model in ("gpt-4.1", "gpt-4o", "gpt-4.1-mini", "gpt-4o-mini"):
            in_c, out_c, tot_c = estimate_judge_cost_usd(
                ref_model, stats.input_tokens, stats.output_tokens
            )
            assert tot_c is not None and in_c is not None and out_c is not None
            lines.append(
                f"  - {ref_model:<12}: ${tot_c:.4f} USD "
                f"(in: ${in_c:.4f}, out: ${out_c:.4f})"
            )
    lines.append(f"Execution time: {stats.elapsed_seconds:.2f}s")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Stratified Independent Human-Review Sampling & Calibration Metrics
# ---------------------------------------------------------------------------


def build_stratified_human_sample(
    judged_dataset: dict[str, Any],
    *,
    sample_size: int = DEFAULT_HUMAN_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
    exclude_review_ids: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a stratified 60-item human calibration sample independent of LLM judgments.

    Stratifies across both documents (``manual``, ``nist``), LLM relevance classes
    (``full``, ``partial``, ``none``), and question categories (``direct``,
    ``semantic``, ``ambiguous``, ``multi``, ``scenario``) so rare ``partial`` and
    ``full`` judgments are well-represented alongside ``none``.

    Optional ``exclude_review_ids`` removes prior calibration items from the sampling
    pool so the human evaluation set remains strictly disjoint from earlier tuning runs.

    Returns two strictly separated artifacts:
    - ``human_blind_sheet``: zero LLM labels/reasoning/relevance, ready for independent
      human annotation.
    - ``llm_answer_key``: hidden LLM judgments keyed by ``review_id`` for later comparison.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")

    excluded = set(exclude_review_ids) if exclude_review_ids else set()

    pool: list[dict[str, Any]] = []
    for q in judged_dataset["questions"]:
        if not q["evidence"]:
            continue
        for cand in q["candidates"]:
            if cand["review_id"] in excluded:
                continue
            llm_rel = cand.get("llm_relevance")
            if llm_rel not in RELEVANCE_CLASSES:
                continue
            pool.append(
                {
                    "review_id": cand["review_id"],
                    "question_id": q["id"],
                    "doc": q["doc"],
                    "category": q["category"],
                    "question": q["question"],
                    "evidence": q["evidence"],
                    "rubric_note": q.get("rubric_note"),
                    "chunk_id": cand["chunk_id"],
                    "page_number": cand.get("page_number"),
                    "source_pages": cand.get("source_pages", []),
                    "text": cand["text"],
                    "llm_supported_labels": list(cand["supported_labels"]),
                    "llm_supporting_quotes": list(cand.get("llm_supporting_quotes", [])),
                    "llm_relevance": llm_rel,
                    "llm_reasoning": cand.get("llm_reasoning", ""),
                }
            )

    if not pool:
        raise ValueError("No judged positive-question candidates available for human sampling")

    actual_size = min(sample_size, len(pool))
    rng = random.Random(seed)

    # Group by (doc, llm_relevance, category) and shuffle within each cell.
    docs = sorted({item["doc"] for item in pool})
    per_doc_quota: dict[str, int] = {}
    base_doc = actual_size // len(docs)
    rem_doc = actual_size % len(docs)
    for idx, doc in enumerate(docs):
        doc_count = sum(1 for item in pool if item["doc"] == doc)
        per_doc_quota[doc] = min(doc_count, base_doc + (1 if idx < rem_doc else 0))

    # Reallocate any unused quota if one document has fewer items than its quota.
    shortfall = actual_size - sum(per_doc_quota.values())
    if shortfall > 0:
        for doc in docs:
            doc_count = sum(1 for item in pool if item["doc"] == doc)
            room = doc_count - per_doc_quota[doc]
            take = min(room, shortfall)
            per_doc_quota[doc] += take
            shortfall -= take

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    for doc in docs:
        doc_quota = per_doc_quota[doc]
        doc_items = [item for item in pool if item["doc"] == doc]
        by_rel_cat: dict[str, dict[str, list[dict[str, Any]]]] = {
            rel: {} for rel in RELEVANCE_CLASSES
        }
        for item in doc_items:
            by_rel_cat[item["llm_relevance"]].setdefault(item["category"], []).append(item)
        for rel in RELEVANCE_CLASSES:
            for cat_list in by_rel_cat[rel].values():
                cat_list.sort(key=lambda x: x["review_id"])
                rng.shuffle(cat_list)

        # Target balanced relevance quotas per doc: prioritize keeping rare partial/full
        # classes well-represented (~40% full, ~20% partial, ~40% none, capped by availability).
        rel_targets = {
            "full": max(1, round(doc_quota * 0.40)),
            "partial": max(1, round(doc_quota * 0.20)),
            "none": doc_quota,
        }
        doc_selected: list[dict[str, Any]] = []

        def _draw_from_rel(rel: str, needed: int) -> None:
            cat_map = by_rel_cat[rel]
            cat_names = sorted(cat_map.keys())
            taken = 0
            while taken < needed and len(doc_selected) < doc_quota:
                progressed = False
                for cat in cat_names:
                    if taken >= needed or len(doc_selected) >= doc_quota:
                        break
                    if cat_map[cat]:
                        item = cat_map[cat].pop()
                        doc_selected.append(item)
                        selected_ids.add(item["review_id"])
                        taken += 1
                        progressed = True
                if not progressed:
                    break

        for rel in ("partial", "full", "none"):
            _draw_from_rel(rel, rel_targets[rel])

        # Top up from any remaining items in this doc if earlier quotas couldn't be filled.
        if len(doc_selected) < doc_quota:
            for rel in ("full", "partial", "none"):
                _draw_from_rel(rel, doc_quota - len(doc_selected))

        selected.extend(doc_selected)

    # Final deterministic shuffle so human reviewers see no ordering by doc or relevance.
    selected.sort(key=lambda item: item["review_id"])
    rng.shuffle(selected)

    human_items: list[dict[str, Any]] = []
    key_entries: dict[str, dict[str, Any]] = {}
    strata_by_doc = Counter()
    strata_by_cat = Counter()
    strata_by_rel = Counter()

    for item in selected:
        strata_by_doc[item["doc"]] += 1
        strata_by_cat[item["category"]] += 1
        strata_by_rel[item["llm_relevance"]] += 1

        # Strictly blind human sheet: ZERO LLM predictions or reasoning included.
        human_items.append(
            {
                "review_id": item["review_id"],
                "question_id": item["question_id"],
                "doc": item["doc"],
                "category": item["category"],
                "question": item["question"],
                "evidence": item["evidence"],
                "rubric_note": item["rubric_note"],
                "chunk_id": item["chunk_id"],
                "page_number": item["page_number"],
                "source_pages": item["source_pages"],
                "text": item["text"],
                "human_supported_labels": [],
                "human_relevance": "",
                "human_notes": "",
            }
        )
        key_entries[item["review_id"]] = {
            "question_id": item["question_id"],
            "doc": item["doc"],
            "category": item["category"],
            "chunk_id": item["chunk_id"],
            "evidence": item["evidence"],
            "llm_supported_labels": item["llm_supported_labels"],
            "llm_supporting_quotes": item["llm_supporting_quotes"],
            "llm_relevance": item["llm_relevance"],
            "llm_reasoning": item["llm_reasoning"],
        }

    human_blind_sheet = {
        "benchmark_version": judged_dataset.get("benchmark_version"),
        "created_at": datetime.now(UTC).isoformat(),
        "sample_seed": seed,
        "sample_size": len(human_items),
        "excluded_review_ids": sorted(excluded),
        "instructions": (
            "Judge each item independently from ORIGINAL CHUNK TEXT ONLY before comparing with "
            "the LLM judge. Fill human_supported_labels (e.g. ['a'] or []) and human_relevance "
            "('full', 'partial', or 'none'). LLM judgments are intentionally hidden in a separate file."
        ),
        "ground_truth_rubric": judged_dataset.get("ground_truth_rubric", {}),
        "items": human_items,
    }
    llm_answer_key = {
        "benchmark_version": judged_dataset.get("benchmark_version"),
        "created_at": datetime.now(UTC).isoformat(),
        "sample_seed": seed,
        "sample_size": len(key_entries),
        "excluded_review_ids": sorted(excluded),
        "judge_model": (judged_dataset.get("judge_metadata") or {}).get("model"),
        "strata_summary": {
            "by_doc": dict(sorted(strata_by_doc.items())),
            "by_category": dict(sorted(strata_by_cat.items())),
            "by_llm_relevance": {rel: strata_by_rel[rel] for rel in RELEVANCE_CLASSES},
        },
        "judgments": key_entries,
    }
    return human_blind_sheet, llm_answer_key


def compute_cohens_kappa(
    y_true: Sequence[str | int],
    y_pred: Sequence[str | int],
    labels: Sequence[str | int],
) -> float:
    """Compute Cohen's Kappa measuring agreement beyond chance.

    ``kappa = (p_o - p_e) / (1 - p_e)`` where ``p_o`` is observed agreement and
    ``p_e`` is expected chance agreement from the product of marginal class frequencies.
    Returns ``1.0`` when both raters unanimously assign the exact same single class.
    """
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")

    observed = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    expected = sum((true_counts[lbl] / n) * (pred_counts[lbl] / n) for lbl in labels)

    if math.isclose(1.0 - expected, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0
    return (observed - expected) / (1.0 - expected)


def _prf_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) safely handling zero denominators."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _summarize_calibration_slice(pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute agreement, Precision, Recall, F1, and Cohen's Kappa for a slice of items."""
    n = len(pairs)
    if n == 0:
        return {"count": 0}

    # 1. Exact label-set agreement.
    exact_matches = sum(
        1 for p in pairs if set(p["human_labels"]) == set(p["llm_labels"])
    )

    # 2. Binary relevance (relevant: len(labels) > 0 vs irrelevant: len(labels) == 0).
    h_bin = [1 if p["human_labels"] else 0 for p in pairs]
    l_bin = [1 if p["llm_labels"] else 0 for p in pairs]
    tp = sum(1 for h, l in zip(h_bin, l_bin, strict=True) if h == 1 and l == 1)
    fp = sum(1 for h, l in zip(h_bin, l_bin, strict=True) if h == 0 and l == 1)
    fn = sum(1 for h, l in zip(h_bin, l_bin, strict=True) if h == 1 and l == 0)
    tn = sum(1 for h, l in zip(h_bin, l_bin, strict=True) if h == 0 and l == 0)
    bin_prec, bin_rec, bin_f1 = _prf_from_counts(tp, fp, fn)
    bin_agreement = (tp + tn) / n
    bin_kappa = compute_cohens_kappa(h_bin, l_bin, labels=(0, 1))

    # 3. Micro-averaged per-label Precision, Recall, F1 (captures partial-credit agreement).
    lbl_tp = lbl_fp = lbl_fn = 0
    for p in pairs:
        h_set = set(p["human_labels"])
        l_set = set(p["llm_labels"])
        lbl_tp += len(h_set & l_set)
        lbl_fp += len(l_set - h_set)
        lbl_fn += len(h_set - l_set)
    micro_prec, micro_rec, micro_f1 = _prf_from_counts(lbl_tp, lbl_fp, lbl_fn)

    # 4. 3-class relevance (full / partial / none) agreement & multiclass Cohen's Kappa.
    h_rel = [p["human_relevance"] for p in pairs]
    l_rel = [p["llm_relevance"] for p in pairs]
    rel_agreement = sum(1 for h, l in zip(h_rel, l_rel, strict=True) if h == l) / n
    rel_kappa = compute_cohens_kappa(h_rel, l_rel, labels=RELEVANCE_CLASSES)

    return {
        "count": n,
        "exact_label_agreement": round(exact_matches / n, 4),
        "binary_relevance": {
            "agreement": round(bin_agreement, 4),
            "precision": round(bin_prec, 4),
            "recall": round(bin_rec, 4),
            "f1": round(bin_f1, 4),
            "cohens_kappa": round(bin_kappa, 4),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        },
        "label_micro": {
            "precision": round(micro_prec, 4),
            "recall": round(micro_rec, 4),
            "f1": round(micro_f1, 4),
            "counts": {"tp": lbl_tp, "fp": lbl_fp, "fn": lbl_fn},
        },
        "three_class_relevance": {
            "agreement": round(rel_agreement, 4),
            "cohens_kappa": round(rel_kappa, 4),
        },
    }


def _infer_relevance(labels: Sequence[str], valid_labels: set[str]) -> str:
    if not labels:
        return "none"
    if set(labels) == valid_labels:
        return "full"
    return "partial"


def compare_human_and_llm(
    human_sample: dict[str, Any],
    llm_key: dict[str, Any],
) -> dict[str, Any]:
    """Compare independent human annotations against hidden LLM judge predictions."""
    key_map = llm_key["judgments"]
    aligned_pairs: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for item in human_sample["items"]:
        review_id = item["review_id"]
        if review_id not in key_map:
            raise ValueError(f"Review ID {review_id!r} missing from LLM answer key")
        llm_entry = key_map[review_id]
        valid_labels = set(item["evidence"].keys())

        human_labels = item.get("human_supported_labels", [])
        if not isinstance(human_labels, list) or not all(isinstance(x, str) for x in human_labels):
            raise ValueError(f"Invalid human_supported_labels on {review_id}")
        unknown = set(human_labels) - valid_labels
        if unknown:
            raise ValueError(f"Invalid human label(s) {sorted(unknown)} on {review_id}")
        human_labels_norm = sorted(set(human_labels))

        raw_human_rel = item.get("human_relevance", "").strip()
        expected_human_rel = _infer_relevance(human_labels_norm, valid_labels)
        if raw_human_rel and raw_human_rel != expected_human_rel:
            raise ValueError(
                f"Inconsistent human_relevance on {review_id}: "
                f"labels={human_labels_norm} implies {expected_human_rel!r}, got {raw_human_rel!r}"
            )
        human_rel = raw_human_rel or expected_human_rel

        llm_labels_norm = sorted(set(llm_entry["llm_supported_labels"]))
        llm_rel = llm_entry["llm_relevance"]

        pair = {
            "review_id": review_id,
            "question_id": item["question_id"],
            "doc": item["doc"],
            "category": item["category"],
            "chunk_id": item["chunk_id"],
            "human_labels": human_labels_norm,
            "human_relevance": human_rel,
            "llm_labels": llm_labels_norm,
            "llm_relevance": llm_rel,
        }
        aligned_pairs.append(pair)
        if human_labels_norm != llm_labels_norm:
            disagreements.append(
                {
                    **pair,
                    "human_notes": item.get("human_notes", ""),
                    "llm_reasoning": llm_entry.get("llm_reasoning", ""),
                }
            )

    docs = sorted({p["doc"] for p in aligned_pairs})
    return {
        "sample_size": len(aligned_pairs),
        "judge_model": llm_key.get("judge_model"),
        "overall": _summarize_calibration_slice(aligned_pairs),
        "by_doc": {
            doc: _summarize_calibration_slice([p for p in aligned_pairs if p["doc"] == doc])
            for doc in docs
        },
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


def format_calibration_report(calibration: dict[str, Any]) -> str:
    """Format Human-LLM calibration metrics for readable console inspection."""
    ov = calibration["overall"]
    b = ov["binary_relevance"]
    m = ov["label_micro"]
    r3 = ov["three_class_relevance"]
    lines = [
        "=== Human vs. LLM-as-a-Judge Calibration ===",
        f"Sample size: {calibration['sample_size']} | Judge model: {calibration.get('judge_model')}",
        f"Exact label-set agreement: {ov['exact_label_agreement']:.4f}",
        (
            f"Binary relevance (relevant vs none): "
            f"agreement={b['agreement']:.4f}, precision={b['precision']:.4f}, "
            f"recall={b['recall']:.4f}, F1={b['f1']:.4f}, Cohen's Kappa={b['cohens_kappa']:.4f}"
        ),
        (
            f"Per-label micro: "
            f"precision={m['precision']:.4f}, recall={m['recall']:.4f}, F1={m['f1']:.4f}"
        ),
        (
            f"3-class relevance (full/partial/none): "
            f"agreement={r3['agreement']:.4f}, Cohen's Kappa={r3['cohens_kappa']:.4f}"
        ),
        f"Disagreements: {calibration['disagreement_count']} / {calibration['sample_size']}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. CLI Orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser with subcommands for judging, human sampling, calibration, and reporting."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_judge = sub.add_parser(
        "judge",
        help="Run LLM-as-a-Judge (or --dry-run / --sample N) on blind_review_dataset.json",
    )
    p_judge.add_argument("--blind-file", type=Path, default=DEFAULT_BLIND_PATH)
    p_judge.add_argument("--output", type=Path, default=DEFAULT_JUDGED_BLIND_PATH)
    p_judge.add_argument("--cache-path", type=Path, default=DEFAULT_JUDGE_CACHE_PATH)
    p_judge.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    p_judge.add_argument("--sample", type=int, default=None, help="Judge a diverse sample of N positive pairs")
    p_judge.add_argument("--review-ids", nargs="+", default=None, help="Judge explicit review_id(s)")
    p_judge.add_argument("--limit", type=int, default=None, help="Judge first N positive pairs")
    p_judge.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    p_judge.add_argument("--workers", type=int, default=1, help="Concurrent API workers (default: 1)")
    p_judge.add_argument("--dry-run", action="store_true")
    p_judge.add_argument("--overwrite", action="store_true")
    p_judge.add_argument("--refresh-cache", action="store_true")

    p_sample = sub.add_parser(
        "sample-human",
        help="Generate a stratified 60-item human calibration sheet (LLM judgments kept separate)",
    )
    p_sample.add_argument("--judged-blind-file", type=Path, default=DEFAULT_JUDGED_BLIND_PATH)
    p_sample.add_argument("--human-output", type=Path, default=DEFAULT_HUMAN_SAMPLE_PATH)
    p_sample.add_argument("--key-output", type=Path, default=DEFAULT_HUMAN_KEY_PATH)
    p_sample.add_argument("--sample-size", type=int, default=DEFAULT_HUMAN_SAMPLE_SIZE)
    p_sample.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    p_sample.add_argument(
        "--exclude-review-ids",
        nargs="+",
        default=None,
        help="Review IDs to exclude from the human review sample",
    )
    p_sample.add_argument(
        "--exclude-calibration-file",
        type=Path,
        default=None,
        help="Calibration JSON file whose cases[].review_id entries are excluded",
    )
    p_sample.add_argument("--overwrite", action="store_true")

    p_compare = sub.add_parser(
        "compare",
        help="Compute Human-LLM agreement, Precision, Recall, F1, and Cohen's Kappa",
    )
    p_compare.add_argument("--human-file", type=Path, default=DEFAULT_HUMAN_SAMPLE_PATH)
    p_compare.add_argument("--key-file", type=Path, default=DEFAULT_HUMAN_KEY_PATH)
    p_compare.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION_REPORT_PATH)
    p_compare.add_argument("--overwrite", action="store_true")

    p_report = sub.add_parser(
        "report",
        help="Score LLM-judged dataset through app.evaluation / askavatar_eval.py",
    )
    p_report.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p_report.add_argument("--judged-blind-file", type=Path, default=DEFAULT_JUDGED_BLIND_PATH)
    p_report.add_argument("--overwrite", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate LLM judging, stratified human sampling, calibration, and benchmark reporting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "judge":
            if args.sample is not None and args.sample < 1:
                parser.error("--sample must be at least 1")
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be at least 1")
            blind_path = args.blind_file.expanduser()
            blind_dataset = json.loads(blind_path.read_text(encoding="utf-8"))
            if args.review_ids is not None:
                selected_ids = list(args.review_ids)
            elif args.sample is not None:
                selected_ids = select_diverse_sample_review_ids(
                    blind_dataset, sample_size=args.sample, seed=args.seed
                )
            else:
                selected_ids = None
            judged_dataset, records, stats = judge_blind_dataset(
                blind_dataset,
                model=args.model,
                cache_path=args.cache_path.expanduser(),
                review_ids=selected_ids,
                limit=args.limit,
                dry_run=args.dry_run,
                refresh_cache=args.refresh_cache,
                max_workers=args.workers,
            )
            if not args.dry_run:
                output_path = args.output.expanduser()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(output_path, judged_dataset, source=blind_path, overwrite=args.overwrite)
                print(f"Saved judged dataset to {output_path}")
            print(format_judge_summary(stats))
            if stats.failed_count > 0:
                parser.exit(
                    1,
                    f"Error: {stats.failed_count} judgment(s) failed. "
                    "Re-run the command to resume from cache.\n",
                )
            return

        if args.command == "sample-human":
            judged_path = args.judged_blind_file.expanduser()
            judged_dataset = json.loads(judged_path.read_text(encoding="utf-8"))
            exclude_ids: list[str] = list(args.exclude_review_ids or [])
            if args.exclude_calibration_file is not None:
                cal_payload = json.loads(
                    args.exclude_calibration_file.expanduser().read_text(encoding="utf-8")
                )
                exclude_ids.extend(case["review_id"] for case in cal_payload.get("cases", []))
            human_sheet, key_sheet = build_stratified_human_sample(
                judged_dataset,
                sample_size=args.sample_size,
                seed=args.seed,
                exclude_review_ids=exclude_ids,
            )
            human_out = args.human_output.expanduser()
            key_out = args.key_output.expanduser()
            write_json(human_out, human_sheet, source=judged_path, overwrite=args.overwrite)
            write_json(key_out, key_sheet, source=judged_path, overwrite=args.overwrite)
            print(f"Saved blind human review sheet ({human_sheet['sample_size']} items) to {human_out}")
            print(f"Saved hidden LLM answer key to {key_out}")
            print(f"Strata: {key_sheet['strata_summary']}")
            return

        if args.command == "compare":
            human_path = args.human_file.expanduser()
            key_path = args.key_file.expanduser()
            human_sample = json.loads(human_path.read_text(encoding="utf-8"))
            llm_key = json.loads(key_path.read_text(encoding="utf-8"))
            calibration = compare_human_and_llm(human_sample, llm_key)
            out_path = args.output.expanduser()
            write_json(out_path, calibration, source=human_path, overwrite=args.overwrite)
            print(f"Saved calibration report to {out_path}")
            print(format_calibration_report(calibration))
            return

        if args.command == "report":
            eval_dir = args.eval_dir.expanduser()
            raw_path = eval_dir / RAW_RETRIEVAL_FILENAME
            judged_blind_path = args.judged_blind_file.expanduser()
            raw_runs = load_jsonl(raw_path)
            judged_blind = json.loads(judged_blind_path.read_text(encoding="utf-8"))
            judged_rows = assemble_judged_rows(raw_runs, judged_blind)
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
