"""Generate V3 contextual summaries for V2 chunks using neighboring chunk context.

Implements Phase 1 of the AskAvatar V3 pipeline:
- Classifies each chunk with ``content_type`` (``cover``, ``dedication``,
  ``table_of_contents``, ``heading``, ``body``, ``exercise``).
- Skips summary generation for front matter (``cover``, ``dedication``,
  ``table_of_contents``), preserving original ``text`` as ``embedding_text``.
- Resolves each chunk's immediate ``prev_chunk_id`` and ``next_chunk_id`` within
  the same document and generates a concise retrieval-optimized description
  (up to 60 words) for substantive chunks.
- Preserves all V2 metadata and original ``text`` untouched while persisting
  per-chunk cache entries atomically so interrupted runs resume cleanly and
  invalidate automatically on text, neighbor, prompt, or model changes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, TypedDict

from openai import APIError, OpenAI
import tiktoken

from app.chunking import ChunkRecord, is_heading
from app.cli import write_json
from app.document_analysis import compute_percentile
from app.embeddings import api_client, format_openai_error, load_chunks
from app.vector_store import CONTENT_TYPES, FRONT_MATTER_CONTENT_TYPES

DEFAULT_INPUT_PATH = Path("storage/chunks_v2.json")
DEFAULT_OUTPUT_PATH = Path("storage/chunks_v3.json")
DEFAULT_CACHE_PATH = Path("storage/v3/contextual_cache.json")
DEFAULT_CONTEXT_MODEL = "gpt-4o-mini"
PROMPT_VERSION = "v3"

SKIPPED_CONTENT_TYPES: frozenset[str] = frozenset(FRONT_MATTER_CONTENT_TYPES)

# Exact V3 prompt for retrieval-optimized contextual descriptions without neighbor bleed.
CONTEXT_SYSTEM_PROMPT = (
    "Generate a concise contextual description optimized for semantic retrieval of the CURRENT passage.\n\n"
    "Rules:\n"
    "- The CURRENT passage is the primary source of information.\n"
    "- Use neighboring passages ONLY to resolve ambiguous references, identify the broader topic, section or relevant Step number.\n"
    "- Never import facts, instructions, examples or arguments found exclusively in neighboring passages.\n"
    "- Preserve specific terminology, Step numbers and key concepts.\n"
    "- Begin directly with the subject matter.\n"
    "- Avoid all meta-commentary such as 'The passage discusses', 'This section explains' or similar introductory phrases.\n"
    "- For transitional passages, describe the transition briefly without summarizing the upcoming material.\n"
    "- Prefer 15–40 words, with a maximum of 60.\n"
    "- Do not speculate or introduce external knowledge.\n"
    "- Return only the contextual description."
)

# Concise descriptions up to 60 words average ~55 BPE tokens; capping completion
# output at 100 tokens prevents verbose drift without truncating concise outputs.
ESTIMATED_OUTPUT_TOKENS_PER_CHUNK = 55
MAX_COMPLETION_TOKENS = 100
CHAT_FRAMING_OVERHEAD_TOKENS = 20

# Reference USD pricing per 1M tokens (input, output) for dry-run cost estimation.
MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}

_START_BOUNDARY_MARKER = "[None — start of document]"
_END_BOUNDARY_MARKER = "[None — end of document]"

_STANDALONE_INT_RE = re.compile(r"^\d{1,4}$")
_TOC_DOTTED_LINE_RE = re.compile(r"\.{2,}\s*\d{1,4}$")
_TOC_TITLE_RE = re.compile(r"\btable\s+of\s+contents\b", re.IGNORECASE)
_DEDICATION_RE = re.compile(
    r"^(?:to\b|dedicated\s+to\b|in\s+memory\s+of\b|acknowledgments?\b)",
    re.IGNORECASE,
)
_COVER_CUES_RE = re.compile(
    r"\b(?:manual|handbook|guide|workbook|version\s+\d|edition)\b",
    re.IGNORECASE,
)
_PROSE_SENTENCE_END_RE = re.compile(r"[A-Za-z]{2,}[.!?](?:\s|$)")
_EXERCISE_CUES_RE = re.compile(
    r"(?:"
    r"how\s+to\s+complete\s+this\s+worksheet|"
    r"write\s+step\s+\d+\s+from\s+memory|"
    r"your\s+example\s*:|"
    r"your\s+trigger\b|"
    r"this\s+is\s+the\s+template\s+you\s+will\s+use|"
    r"questions\s+for\s+(?:reflection|discussion|self[- ]examination)|"
    r"draw\s+a\s+circle\s+around|"
    r"fill\s+the\s+columns|"
    r"complete\s+three\s+circles|"
    r"write\s+your\s+own\b|"
    r"blank\s+sobriety\s+plan|"
    r"discuss\s+these\s+responses|"
    r"keep\s+a\s+daily\s+log|"
    r"write\s+down\s+\d+"
    r")",
    re.IGNORECASE,
)
_DIVIDER_HEADING_RE = re.compile(
    r"^(?:part\s+\d+|chapter\s+\d+|step\s+\d+|example\s*[-–—]|"
    r"\d+(?:st|nd|rd|th)\s+sample\b|survival\b|recovery\b)",
    re.IGNORECASE,
)


class CacheEntry(TypedDict):
    """Per-chunk cached contextual summary with invalidation key and token metrics."""

    cache_key: str
    contextual_summary: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    updated_at: str


@dataclass(frozen=True)
class ContextualizationStats:
    """Observability metrics for contextual summary generation or dry-run estimation."""

    total_chunks: int
    processed_chunks: int
    generated_count: int
    reused_count: int
    skipped_count: int
    failed_count: int
    content_type_counts: dict[str, int]
    input_tokens: int
    output_tokens: int
    estimated_input_cost_usd: float | None
    estimated_output_cost_usd: float | None
    estimated_total_cost_usd: float | None
    elapsed_seconds: float
    model: str
    prompt_version: str
    dry_run: bool


# Callable signature for injecting mocked generators in offline tests.
SummaryGenerator = Callable[[str, str, str, str], tuple[str, int, int]]


def _is_table_of_contents(text: str) -> bool:
    """Detect table-of-contents chunks via title, dotted-leader rows, or alternating page numbers."""
    if _TOC_TITLE_RE.search(text):
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    dotted_matches = sum(1 for line in lines if _TOC_DOTTED_LINE_RE.search(line))
    # Catch both full TOC blocks (>=3 dotted rows) and short 1-2 line TOC/List-of-Figures tails
    # where every non-empty line is a dotted-leader entry ending in a page number.
    if dotted_matches >= 3 or (dotted_matches >= 1 and dotted_matches == len(lines)):
        return True
    if len(lines) < 4:
        return False

    int_indices = [idx for idx, line in enumerate(lines) if _STANDALONE_INT_RE.fullmatch(line)]
    non_int_lines = [line for line in lines if not _STANDALONE_INT_RE.fullmatch(line)]
    if len(int_indices) >= 2 and non_int_lines:
        int_values = [int(lines[idx]) for idx in int_indices]
        int_ratio = len(int_indices) / len(lines)
        # Genuine TOC entries alternate title -> page_number with non-decreasing page
        # numbers (unlike consecutive blank worksheet row numbers 1, 2, 3, ..., 8).
        alternating_entries = sum(
            1 for idx in int_indices if idx > 0 and not _STANDALONE_INT_RE.fullmatch(lines[idx - 1])
        )
        is_monotonic_pages = int_values == sorted(int_values) and len(set(int_values)) >= 2
        sorted_lens = sorted(len(line) for line in non_int_lines)
        median_len = compute_percentile(sorted_lens, 50.0)
        avg_words = sum(len(line.split()) for line in non_int_lines) / len(non_int_lines)
        if (
            is_monotonic_pages
            and alternating_entries >= 2
            and (alternating_entries / len(int_indices)) >= 0.75
            and int_ratio >= 0.25
            and median_len <= 65.0
            and avg_words <= 10.0
        ):
            return True

    return False


def classify_content_type(chunk: ChunkRecord) -> str:
    """Classify a chunk into one of ``CONTENT_TYPES`` deterministically.

    Preserves an explicit valid ``content_type`` if already set on the chunk;
    otherwise applies structural rules ordered from highest-specificity front
    matter (``table_of_contents``, ``dedication``, ``cover``) to substantive
    content (``exercise``, ``heading``, ``body``).
    """
    existing = chunk.get("content_type")
    if isinstance(existing, str) and existing in CONTENT_TYPES:
        return existing

    text = chunk["text"].strip()
    page_number = chunk.get("page_number", 1)

    if _is_table_of_contents(text):
        return "table_of_contents"

    if page_number <= 3 and len(text) <= 250 and _DEDICATION_RE.match(text):
        return "dedication"

    if (
        page_number == 1
        and len(text) <= 250
        and not _PROSE_SENTENCE_END_RE.search(text)
        and (_COVER_CUES_RE.search(text) or len(text.splitlines()) <= 5)
    ):
        return "cover"

    if _EXERCISE_CUES_RE.search(text):
        return "exercise"

    # Standalone short headings or section/example dividers without prose sentences.
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if is_heading(text):
        return "heading"
    if (
        len(text) <= 120
        and len(non_empty_lines) <= 4
        and not _PROSE_SENTENCE_END_RE.search(text)
        and _DIVIDER_HEADING_RE.match(text)
    ):
        return "heading"

    # Prompt-only reflection questions without explanatory prose belong to exercise.
    if text.count("?") >= 2 and len(text) <= 350 and not text.endswith("."):
        return "exercise"

    return "body"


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


def estimate_token_count(text: str, encoder: tiktoken.Encoding | None = None) -> int:
    """Count tokens using tiktoken when available, or a deterministic char heuristic."""
    if not text:
        return 0
    if encoder is not None:
        return len(encoder.encode_ordinary(text))
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, float | None, float | None]:
    """Estimate USD cost for ``(input_tokens, output_tokens)`` if model pricing is known."""
    pricing = MODEL_PRICING_PER_MILLION.get(model)
    if pricing is None:
        return None, None, None
    input_rate, output_rate = pricing
    input_cost = (input_tokens / 1_000_000) * input_rate
    output_cost = (output_tokens / 1_000_000) * output_rate
    return input_cost, output_cost, input_cost + output_cost


def resolve_neighbor_texts(
    chunk: ChunkRecord,
    chunks_by_id: dict[str, ChunkRecord],
) -> tuple[str | None, str | None]:
    """Resolve immediate previous and next chunk texts within the same document.

    Guard against document-boundary leakage by ignoring any neighbor link whose
    ``document_name`` differs from the current chunk.
    """
    doc_name = chunk.get("document_name")
    prev_text: str | None = None
    next_text: str | None = None

    prev_id = chunk.get("prev_chunk_id")
    if isinstance(prev_id, str) and prev_id:
        prev_chunk = chunks_by_id.get(prev_id)
        if prev_chunk is not None and prev_chunk.get("document_name") == doc_name:
            prev_text = prev_chunk["text"]

    next_id = chunk.get("next_chunk_id")
    if isinstance(next_id, str) and next_id:
        next_chunk = chunks_by_id.get(next_id)
        if next_chunk is not None and next_chunk.get("document_name") == doc_name:
            next_text = next_chunk["text"]

    return prev_text, next_text


def build_user_message(
    current_text: str,
    prev_text: str | None,
    next_text: str | None,
) -> str:
    """Format previous, current, and next passages with explicit document boundaries."""
    prev_block = prev_text if prev_text is not None else _START_BOUNDARY_MARKER
    next_block = next_text if next_text is not None else _END_BOUNDARY_MARKER
    return (
        f"PREVIOUS PASSAGE:\n{prev_block}\n\n"
        f"CURRENT PASSAGE:\n{current_text}\n\n"
        f"NEXT PASSAGE:\n{next_block}"
    )


def compute_cache_key(
    *,
    current_text: str,
    prev_text: str | None,
    next_text: str | None,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    system_prompt: str = CONTEXT_SYSTEM_PROMPT,
) -> str:
    """Compute a deterministic SHA-256 cache key that invalidates on any context change.

    Includes prompt version, prompt text digest, model name, current chunk text,
    and both neighbor texts so changing any upstream input forces regeneration.
    """
    prompt_digest = sha256(system_prompt.encode("utf-8")).hexdigest()
    payload = json.dumps(
        [
            prompt_version,
            prompt_digest,
            model,
            current_text,
            prev_text or "",
            next_text or "",
        ],
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def load_cache(cache_path: Path) -> dict[str, CacheEntry]:
    """Load persisted per-chunk summary cache if present; return empty dict if absent."""
    resolved = cache_path.expanduser()
    if not resolved.exists():
        return {}
    with resolved.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in contextualization cache {resolved}")
    entries: dict[str, CacheEntry] = {}
    for chunk_id, entry in data.items():
        if (
            isinstance(chunk_id, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("cache_key"), str)
            and isinstance(entry.get("contextual_summary"), str)
            and entry["contextual_summary"].strip()
        ):
            entries[chunk_id] = entry  # type: ignore[assignment]
    return entries


def save_cache_atomic(cache_path: Path, cache: dict[str, CacheEntry]) -> None:
    """Atomically persist the per-chunk summary cache so interruptions never corrupt it."""
    resolved = cache_path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cache, indent=2, ensure_ascii=False) + "\n"
    with TemporaryDirectory(prefix=".ctx-cache-", dir=resolved.parent) as temp_dir:
        temp_file = Path(temp_dir) / resolved.name
        temp_file.write_text(payload, encoding="utf-8")
        temp_file.replace(resolved)


def build_embedding_text(contextual_summary: str, original_text: str) -> str:
    """Combine a contextual summary with the untouched original chunk text for embedding."""
    return f"{contextual_summary.strip()}\n\n{original_text}"


def request_contextual_summary(
    client: OpenAI,
    *,
    model: str,
    system_prompt: str,
    user_message: str,
) -> tuple[str, int, int]:
    """Call OpenAI Chat Completions and return ``(summary, input_tokens, output_tokens)``."""
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=MAX_COMPLETION_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    if not response.choices:
        raise ValueError("OpenAI returned an empty choices list for contextual summary")
    raw_content = response.choices[0].message.content or ""
    summary = " ".join(raw_content.strip().split())
    if not summary:
        raise ValueError("OpenAI returned a blank contextual summary")

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    input_tokens = int(prompt_tokens) if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) else 0
    output_tokens = (
        int(completion_tokens) if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else 0
    )
    return summary, input_tokens, output_tokens


def contextualize_chunks(
    chunks: Sequence[ChunkRecord],
    *,
    model: str = DEFAULT_CONTEXT_MODEL,
    prompt_version: str = PROMPT_VERSION,
    system_prompt: str = CONTEXT_SYSTEM_PROMPT,
    cache_path: Path | None = None,
    limit: int | None = None,
    chunk_ids: Sequence[str] | None = None,
    dry_run: bool = False,
    refresh_cache: bool = False,
    generator: SummaryGenerator | None = None,
) -> tuple[list[dict[str, Any]], ContextualizationStats]:
    """Classify chunks and generate or reuse contextual summaries without mutating inputs.

    Front matter chunks (``cover``, ``dedication``, ``table_of_contents``) skip
    LLM summary generation and use their original ``text`` directly as
    ``embedding_text``. Neighbor lookups always reference the full ``chunks``
    sequence even when ``limit`` or ``chunk_ids`` selects a subset.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    started = perf_counter()
    chunks_by_id: dict[str, ChunkRecord] = {chunk["chunk_id"]: chunk for chunk in chunks}

    if chunk_ids is not None:
        target_chunks: list[ChunkRecord] = []
        for requested_id in chunk_ids:
            if requested_id not in chunks_by_id:
                raise ValueError(f"Requested chunk_id {requested_id!r} not found in input chunks")
            target_chunks.append(chunks_by_id[requested_id])
        if limit is not None:
            target_chunks = target_chunks[:limit]
    else:
        target_chunks = list(chunks[:limit]) if limit is not None else list(chunks)

    cache: dict[str, CacheEntry] = load_cache(cache_path) if cache_path is not None else {}
    encoder = _get_token_encoder(model) if dry_run else None
    system_prompt_tokens = estimate_token_count(system_prompt, encoder) if dry_run else 0

    results: list[dict[str, Any]] = []
    type_counter: Counter[str] = Counter()
    generated_count = 0
    reused_count = 0
    skipped_count = 0
    failed_count = 0
    total_input_tokens = 0
    total_output_tokens = 0

    client_context: OpenAI | None = None
    try:
        for chunk in target_chunks:
            chunk_id = chunk["chunk_id"]
            original_text = chunk["text"]
            content_type = classify_content_type(chunk)
            type_counter[content_type] += 1

            # Copy all V2 fields without mutating the caller's record or original text.
            enriched: dict[str, Any] = dict(chunk)
            enriched["content_type"] = content_type

            # Skip summary generation for front matter; embed original text directly.
            if content_type in SKIPPED_CONTENT_TYPES:
                enriched["contextual_summary"] = None
                enriched["embedding_text"] = original_text
                skipped_count += 1
                results.append(enriched)
                continue

            prev_text, next_text = resolve_neighbor_texts(chunk, chunks_by_id)
            cache_key = compute_cache_key(
                current_text=original_text,
                prev_text=prev_text,
                next_text=next_text,
                model=model,
                prompt_version=prompt_version,
                system_prompt=system_prompt,
            )

            cached_entry = None if refresh_cache else cache.get(chunk_id)
            if cached_entry is not None and cached_entry["cache_key"] == cache_key:
                summary = cached_entry["contextual_summary"]
                enriched["contextual_summary"] = summary
                enriched["embedding_text"] = build_embedding_text(summary, original_text)
                reused_count += 1
                results.append(enriched)
                continue

            user_message = build_user_message(original_text, prev_text, next_text)
            if dry_run:
                est_in = (
                    system_prompt_tokens
                    + estimate_token_count(user_message, encoder)
                    + CHAT_FRAMING_OVERHEAD_TOKENS
                )
                total_input_tokens += est_in
                total_output_tokens += ESTIMATED_OUTPUT_TOKENS_PER_CHUNK
                generated_count += 1
                results.append(enriched)
                continue

            try:
                if generator is not None:
                    summary, in_tok, out_tok = generator(model, system_prompt, user_message, chunk_id)
                else:
                    if client_context is None:
                        client_context = api_client()
                    summary, in_tok, out_tok = request_contextual_summary(
                        client_context,
                        model=model,
                        system_prompt=system_prompt,
                        user_message=user_message,
                    )
            except APIError as exc:
                failed_count += 1
                print(
                    f"Warning: failed contextualizing chunk {chunk_id}: {format_openai_error(exc)}",
                    flush=True,
                )
                results.append(enriched)
                continue
            except Exception as exc:
                failed_count += 1
                print(f"Warning: failed contextualizing chunk {chunk_id}: {exc}", flush=True)
                results.append(enriched)
                continue

            enriched["contextual_summary"] = summary
            enriched["embedding_text"] = build_embedding_text(summary, original_text)
            generated_count += 1
            total_input_tokens += in_tok
            total_output_tokens += out_tok

            cache[chunk_id] = {
                "cache_key": cache_key,
                "contextual_summary": summary,
                "model": model,
                "prompt_version": prompt_version,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            # Flush atomically after each chunk so any interruption resumes without rework.
            if cache_path is not None:
                save_cache_atomic(cache_path, cache)

            results.append(enriched)
    finally:
        if client_context is not None:
            client_context.close()

    in_cost, out_cost, total_cost = estimate_cost_usd(
        model, total_input_tokens, total_output_tokens
    )
    content_type_counts = {ctype: type_counter[ctype] for ctype in CONTENT_TYPES}
    stats = ContextualizationStats(
        total_chunks=len(chunks),
        processed_chunks=len(target_chunks),
        generated_count=generated_count,
        reused_count=reused_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        content_type_counts=content_type_counts,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        estimated_input_cost_usd=in_cost,
        estimated_output_cost_usd=out_cost,
        estimated_total_cost_usd=total_cost,
        elapsed_seconds=perf_counter() - started,
        model=model,
        prompt_version=prompt_version,
        dry_run=dry_run,
    )
    return results, stats


def format_contextualization_summary(stats: ContextualizationStats) -> str:
    """Format content types, token usage, generated/reused/skipped/failed counts, and cost."""
    mode = "DRY RUN (no API calls made)" if stats.dry_run else "GENERATION COMPLETE"
    gen_label = "Summaries planned for API generation" if stats.dry_run else "Summaries generated"
    token_prefix = "Estimated" if stats.dry_run else "Actual"
    type_breakdown = ", ".join(
        f"{ctype}={stats.content_type_counts[ctype]}" for ctype in CONTENT_TYPES
    )

    lines = [
        f"=== V3 Contextual Summary {mode} ===",
        f"Model: {stats.model} | Prompt version: {stats.prompt_version}",
        f"Target chunks: {stats.processed_chunks:,} / {stats.total_chunks:,}",
        f"Content types: {type_breakdown}",
        f"{gen_label}: {stats.generated_count:,}",
        f"Summaries reused from cache: {stats.reused_count:,}",
        f"Summaries skipped (front matter): {stats.skipped_count:,}",
        f"Failures: {stats.failed_count:,}",
        (
            f"{token_prefix} tokens (input / output / total): "
            f"{stats.input_tokens:,} / {stats.output_tokens:,} / "
            f"{stats.input_tokens + stats.output_tokens:,}"
        ),
    ]
    if stats.estimated_total_cost_usd is not None:
        lines.append(
            f"Estimated API cost (USD): ${stats.estimated_total_cost_usd:.4f} "
            f"(input: ${stats.estimated_input_cost_usd:.4f}, "
            f"output: ${stats.estimated_output_cost_usd:.4f})"
        )
    else:
        lines.append(f"Estimated API cost (USD): unavailable (no reference pricing for {stats.model!r})")
    lines.append(f"Execution time: {stats.elapsed_seconds:.2f}s")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for V3 contextual summary generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "chunks_path",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to V2 chunk records JSON (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path for V3 contextualized chunks JSON (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"Path for resumable per-chunk cache JSON (default: {DEFAULT_CACHE_PATH})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_CONTEXT_MODEL,
        help=f"OpenAI chat model for contextual summaries (default: {DEFAULT_CONTEXT_MODEL})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of leading chunks to process (useful for manual sample inspection)",
    )
    parser.add_argument(
        "--chunk-ids",
        nargs="+",
        default=None,
        help="Optional explicit chunk IDs to process (neighbor lookups still use the full input file)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate input/output tokens and cost without calling OpenAI or writing output",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing --output file",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore valid cached summaries and regenerate via OpenAI",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate loading V2 chunks, contextual summary generation, saving, and reporting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.model.strip():
        parser.error("--model must be nonblank")

    input_path = args.chunks_path.expanduser()
    output_path = args.output.expanduser()
    cache_path = args.cache_path.expanduser()

    try:
        chunks, _ = load_chunks(input_path)
        enriched, stats = contextualize_chunks(
            chunks,
            model=args.model,
            cache_path=cache_path,
            limit=args.limit,
            chunk_ids=args.chunk_ids,
            dry_run=args.dry_run,
            refresh_cache=args.refresh_cache,
        )
        if not args.dry_run:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(output_path, enriched, source=input_path, overwrite=args.overwrite)
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if not args.dry_run:
        print(f"Saved contextualized chunks to {output_path}")
    print(format_contextualization_summary(stats))
    if stats.failed_count > 0:
        parser.exit(
            1,
            f"Error: {stats.failed_count} chunk(s) failed contextualization. "
            "Re-run the command to resume from cached progress.\n",
        )


if __name__ == "__main__":
    main()
