"""Split saved PDF page records into V1 fixed-window or V2 structure-aware chunks.

Strategies:
- ``fixed`` (V1): Overlapping character windows preserved for baseline benchmarking.
- ``recursive`` (V2): Greedy paragraph packing within page boundaries, heading
  preservation, and recursive fallback splitting (meaningful lines -> sentences
  -> words -> characters) for oversized paragraphs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, pairwise
import json
from pathlib import Path
import re
from typing import NotRequired, TypedDict

from app.cli import write_json
from app.document_analysis import (
    compute_percentile,
    extract_page_paragraphs,
    validate_page_records,
)
from app.preprocessing import hash_paragraph
from app.sources import (
    SOURCE_TYPE_HTML,
    SOURCE_TYPE_PDF,
    SOURCE_TYPE_SRT,
    PdfLocation,
    SourceDocument,
    SourceLocation,
    TextBlock,
    format_citation,
    validate_source_document,
)

STRATEGY_FIXED = "fixed"
STRATEGY_RECURSIVE = "recursive"
STRATEGY_BLOCKS = "blocks"
VERSION_V1 = "v1"
VERSION_V2 = "v2"
VERSION_AA002 = "aa002"

DEFAULT_CHUNK_SIZE = 800
DEFAULT_V1_OVERLAP = 150
DEFAULT_V2_OVERLAP = 0
DEFAULT_SRT_GAP_MS = 30_000
SMALL_CHUNK_THRESHOLD = 100
PARAGRAPH_SEPARATOR = "\n\n"
SRT_CUE_SEPARATOR = "\n"
FALLBACK_LEVELS: tuple[str, ...] = ("line", "sentence", "word", "char")

# Bullet / numbered list prefixes (including standalone bullet glyphs on their own line,
# which PyMuPDF sometimes emits before list text).
_LIST_LINE_RE = re.compile(
    r"^[ \t]*(?:[•▪◦‣–—*-](?:[ \t]+|$)|o[ \t]+|\d+[.)][ \t]+|[A-Za-z][.)][ \t]+)"
)
_TABULAR_LINE_RE = re.compile(r"\t|\|| {2,}")
_SENTENCE_BREAK_RE = re.compile(r'([.!?]["”’\')\]\}]*)(\s+)')
_WORD_SPAN_RE = re.compile(r"\S+")
_HAS_LETTER_RE = re.compile(r"[A-Za-z]")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s+|(?:chapter|section|part|step|appendix|foreword|introduction|"
    r"overview|summary|conclusion|table|figure|module|unit|week)\b)",
    re.IGNORECASE,
)

# Common abbreviations that end with a period but do not terminate a sentence.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "fig.",
        "no.",
        "vol.",
        "p.",
        "pp.",
        "u.s.",
        "u.s.a.",
        "a.m.",
        "p.m.",
    }
)

# Minor function words ignored when checking title-case capitalization in headings.
_MINOR_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "per",
        "the",
        "to",
        "vs",
        "with",
    }
)


class ChunkRecord(TypedDict):
    """Chunk schema compatible with V1 fixed-window, V2 recursive, and AA-002 block chunking."""

    chunk_id: str
    document_name: str
    page_number: NotRequired[int]
    text: str
    start_char: NotRequired[int]
    end_char: NotRequired[int]
    source_id: NotRequired[str]
    source_type: NotRequired[str]
    title: NotRequired[str]
    canonical_url: NotRequired[str | None]
    block_ids: NotRequired[list[str]]
    locations: NotRequired[list[SourceLocation]]
    citation: NotRequired[str]
    chunk_index: NotRequired[int]
    paragraph_ids: NotRequired[list[str]]
    source_pages: NotRequired[list[int]]
    paragraph_source_pages: NotRequired[dict[str, list[int]]]
    strategy: NotRequired[str]
    strategy_version: NotRequired[str]
    split_fallback: NotRequired[str | None]
    prev_chunk_id: NotRequired[str | None]
    next_chunk_id: NotRequired[str | None]
    content_type: NotRequired[str]
    contextual_summary: NotRequired[str | None]
    embedding_text: NotRequired[str]


@dataclass(frozen=True)
class ParagraphSpan:
    """One non-empty paragraph with exact page offsets and per-paragraph provenance."""

    paragraph_id: str
    paragraph_index: int
    start_char: int
    end_char: int
    text: str
    source_pages: tuple[int, ...]


@dataclass(frozen=True)
class SplitPiece:
    """One slice produced by recursively splitting an oversized paragraph."""

    start_char: int
    end_char: int
    text: str
    fallback: str


@dataclass(frozen=True)
class ChunkingMetrics:
    """Summary metrics for evaluating and comparing chunking outputs."""

    total_chunks: int
    min_chars: int
    avg_chars: float
    median_chars: float
    p90_chars: float
    p95_chars: float
    max_chars: int
    small_chunks_below_100: int
    oversized_paragraphs: int
    fallback_counts: dict[str, int]


# ---------------------------------------------------------------------------
# V1 Fixed-Window Chunking (preserved for baseline benchmarking)
# ---------------------------------------------------------------------------


def validate_window(chunk_size: int, overlap: int) -> None:
    """Validate chunk window size and overlap bounds."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and less than chunk_size")


def _windows(text: str, chunk_size: int, overlap: int) -> Iterator[tuple[int, int, str]]:
    """Yield nonblank fixed-size character windows in O(N) time and O(1) extra space."""
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        passage = text[start:end]
        if passage.strip():
            yield start, end, passage
        if end == len(text):
            break
        start += step


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_V1_OVERLAP,
) -> list[str]:
    """Return the nonblank V1 fixed-size character windows of a single page."""
    validate_window(chunk_size, overlap)
    return [passage for _, _, passage in _windows(text, chunk_size, overlap)]


def chunk_pages(
    pages: Iterable[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_V1_OVERLAP,
) -> list[ChunkRecord]:
    """V1 strategy: chunk pages into fixed overlapping windows retaining source offsets.

    Time complexity: O(N) over total page characters; space complexity: O(N).
    """
    validate_window(chunk_size, overlap)
    validated_pages = validate_page_records(pages)
    chunks: list[ChunkRecord] = []
    for page in validated_pages:
        name = page["document_name"]
        number = page["page_number"]
        text = page["text"]
        for start, end, passage in _windows(text, chunk_size, overlap):
            identity = json.dumps([name, number, start, end, passage])
            chunks.append(
                {
                    "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
                    "document_name": name,
                    "page_number": number,
                    "text": passage,
                    "start_char": start,
                    "end_char": end,
                }
            )
    return chunks


# ---------------------------------------------------------------------------
# V2 Paragraph Extraction, Provenance Resolution, and Heading Detection
# ---------------------------------------------------------------------------


def _build_exact_duplicate_lookup(page: dict) -> dict[str, list[int]]:
    """Map normalized paragraph SHA-256 hashes to their deduplicated source pages.

    Preprocessing stores exact-duplicate provenance at the page level in
    ``page["exact_duplicates"]`` while also aggregating all page numbers into
    ``page["source_pages"]``. Indexing by ``paragraph_hash`` ensures only the
    specific canonical duplicate paragraph inherits extra source pages, never
    unrelated paragraphs sharing the same page.
    """
    lookup: dict[str, list[int]] = {}
    raw_duplicates = page.get("exact_duplicates")
    if not isinstance(raw_duplicates, list):
        return lookup

    for ref in raw_duplicates:
        if not isinstance(ref, dict):
            continue
        para_hash = ref.get("paragraph_hash")
        ref_pages = ref.get("source_pages")
        if not isinstance(para_hash, str) or not isinstance(ref_pages, list):
            continue
        valid_pages = sorted(
            {p for p in ref_pages if type(p) is int and p >= 1}
        )
        if valid_pages:
            lookup[para_hash] = valid_pages
    return lookup


def _locate_paragraph_span(page_text: str, paragraph_text: str, cursor: int) -> tuple[int, int]:
    """Locate a paragraph's exact (start, end) character offsets in ``page_text``.

    In cleaned pages (``\\n`` line endings), ``str.find`` succeeds directly.
    If raw input uses ``\\r\\n`` or ``\\r``, fall back to a whitespace-flexible
    search starting at ``cursor`` so offsets remain exact in the original string.
    """
    start = page_text.find(paragraph_text, cursor)
    if start != -1:
        return start, start + len(paragraph_text)

    # Fallback for raw inputs with CRLF/CR line endings inside a paragraph.
    pattern = re.compile(r"(?:\r\n|\r|\n)".join(re.escape(line) for line in paragraph_text.split("\n")))
    match = pattern.search(page_text, cursor)
    if match is not None:
        return match.start(), match.end()

    # Defensive fallback if external input had unexpected normalization differences.
    return cursor, min(cursor + len(paragraph_text), len(page_text))


def _extract_page_paragraph_spans(page: dict) -> list[ParagraphSpan]:
    """Extract non-empty paragraphs with exact page offsets and paragraph-level provenance.

    Reuses ``app.document_analysis.extract_page_paragraphs`` (which delegates to
    ``app.preprocessing.split_paragraphs``) so paragraph boundaries stay identical
    across preprocessing, EDA, and V2 chunking.
    """
    page_number = page["page_number"]
    page_text = page["text"]
    raw_paragraphs = extract_page_paragraphs(page)
    duplicate_lookup = _build_exact_duplicate_lookup(page)

    spans: list[ParagraphSpan] = []
    cursor = 0
    for record in raw_paragraphs:
        para_text = record["text"]
        para_index = record["paragraph_index"]
        start_char, end_char = _locate_paragraph_span(page_text, para_text, cursor)
        cursor = end_char

        para_hash = hash_paragraph(para_text)
        matched_pages = duplicate_lookup.get(para_hash)
        if matched_pages:
            source_pages = tuple(sorted(set(matched_pages) | {page_number}))
        else:
            source_pages = (page_number,)

        spans.append(
            ParagraphSpan(
                paragraph_id=f"p{page_number}_para{para_index}",
                paragraph_index=para_index,
                start_char=start_char,
                end_char=end_char,
                text=para_text,
                source_pages=source_pages,
            )
        )
    return spans


def _looks_title_cased(text: str) -> bool:
    """Return True if a short phrase uses title-case or uppercase capitalization."""
    words = [token.strip("“”\"'()[]{}:;,-–—?!") for token in text.split()]
    alpha_words = [word for word in words if _HAS_LETTER_RE.search(word)]
    if not alpha_words:
        return False

    if all(word.isupper() for word in alpha_words):
        return True

    significant = [
        word
        for idx, word in enumerate(alpha_words)
        if idx == 0 or word.lower() not in _MINOR_TITLE_WORDS
    ]
    if not significant:
        return False
    capitalized = sum(1 for word in significant if word[0].isupper())
    return (capitalized / len(significant)) >= 0.7


def is_heading(text: str) -> bool:
    """Heuristically identify headings that should stay attached to following content.

    Designed to be conservative so ordinary short prose sentences (ending in
    ``.`` or ``!``) and bullet items are not misclassified as headings.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 120 or not _HAS_LETTER_RE.search(stripped):
        return False
    if stripped.count("\n") > 1:
        return False
    if _LIST_LINE_RE.match(stripped):
        return False

    # Lead-in headings/labels ending with a colon introduce the following content.
    if stripped.endswith(":"):
        return True

    # Ordinary declarative/exclamatory sentences are body prose, not headings.
    if stripped[-1] in ".!":
        return False

    if _HEADING_PREFIX_RE.match(stripped):
        return True

    words = stripped.split()
    return len(stripped) <= 80 and len(words) <= 12 and _looks_title_cased(stripped)


# ---------------------------------------------------------------------------
# V2 Recursive Splitting for Oversized Paragraphs
# ---------------------------------------------------------------------------


def _line_record_spans(text: str) -> list[tuple[int, int]]:
    """Return exact (start, end) offsets of every non-empty line in ``text``."""
    spans: list[tuple[int, int]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line_content = raw_line.rstrip("\r\n")
        if line_content.strip():
            lead_trim = len(line_content) - len(line_content.lstrip())
            trail_trim = len(line_content.rstrip())
            spans.append((offset + lead_trim, offset + trail_trim))
        offset += len(raw_line)
    return spans


def _meaningful_line_spans(text: str) -> list[tuple[int, int]]:
    """Extract logical line-level spans for lists and tables, skipping wrapped prose.

    Two structured layouts qualify for line-level splitting:
    1. Lists (>= 2 bullet/numbered markers): each marker line is grouped with any
       following wrapped continuation lines so ordinary PDF line wrapping inside a
       single list item is never broken.
    2. Tables / catalogs (>= 3 lines with short median line length <= 45 chars or
       explicit tabular column separators): each non-empty line is a logical row.

    Wide prose paragraphs wrapped by PDF layout return ``[]`` so the recursive
    splitter proceeds directly to sentence boundaries.
    """
    line_spans = _line_record_spans(text)
    if len(line_spans) < 2:
        return []

    lines = [text[start:end] for start, end in line_spans]
    list_indices = [idx for idx, line in enumerate(lines) if _LIST_LINE_RE.match(line)]

    # Case 1: Bulleted or numbered list — keep wrapped continuation lines with their item.
    if len(list_indices) >= 2:
        grouped: list[tuple[int, int]] = []
        current_start, current_end = line_spans[0]
        for idx in range(1, len(line_spans)):
            line_start, line_end = line_spans[idx]
            is_new_item = _LIST_LINE_RE.match(lines[idx]) is not None
            # Also start a new unit if a standalone short ALL-CAPS section banner
            # appears between list groups (e.g., "HERE ARE A COUPLE OF EXAMPLES:").
            is_banner = (
                not is_new_item
                and len(lines[idx]) <= 80
                and lines[idx].isupper()
                and _HAS_LETTER_RE.search(lines[idx]) is not None
            )
            if is_new_item or is_banner:
                grouped.append((current_start, current_end))
                current_start, current_end = line_start, line_end
            else:
                current_end = line_end
        grouped.append((current_start, current_end))
        return grouped if len(grouped) >= 2 else []

    # Case 2: Table / TOC / short-row catalog (avoid splitting wide PDF-wrapped prose).
    if len(line_spans) >= 3:
        sorted_lengths = sorted(end - start for start, end in line_spans)
        median_line_len = compute_percentile(sorted_lengths, 50.0)
        tabular_count = sum(1 for line in lines if _TABULAR_LINE_RE.search(line))
        if median_line_len <= 45.0 or tabular_count >= 2:
            return line_spans

    return []


def _is_abbreviation_ending(text: str, punct_end: int) -> bool:
    """Return True if a period at ``punct_end`` closes a common abbreviation or initial."""
    prefix = text[:punct_end].rstrip("\"'”’)]}")
    if not prefix.endswith("."):
        return False
    token = prefix.split()[-1].lstrip("\"'“‘([{")
    lowered = token.lower()
    if lowered in _ABBREVIATIONS:
        return True
    # Single-letter middle initial or acronym component (e.g., "J.", "A.").
    if len(token) == 2 and token[0].isalpha():
        return True
    return False


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split prose into sentence (start, end) spans, treating PDF line wraps as spaces.

    Time complexity: O(L) where L = len(text); space complexity: O(L).
    """
    spans: list[tuple[int, int]] = []
    sent_start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        punct_end = match.end(1)
        if match.group(1).startswith(".") and _is_abbreviation_ending(text, punct_end):
            continue
        seg = text[sent_start:punct_end]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg.rstrip())
            spans.append((sent_start + lead, sent_start + trail))
        sent_start = match.end(2)

    tail = text[sent_start:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        trail = len(tail.rstrip())
        spans.append((sent_start + lead, sent_start + trail))

    return spans if len(spans) >= 2 else []


def _word_spans(text: str) -> list[tuple[int, int]]:
    """Split text into whitespace-delimited word (start, end) spans in O(L) time."""
    spans = [(match.start(), match.end()) for match in _WORD_SPAN_RE.finditer(text)]
    return spans if len(spans) >= 2 else []


def _char_split_pieces(
    text: str,
    *,
    base_offset: int,
    max_chunk_size: int,
    first_max_size: int,
    overlap: int,
) -> list[SplitPiece]:
    """Last-resort character-level split enforcing strict max size and termination.

    Time complexity: O(L) where L = len(text); space complexity: O(L).
    """
    pieces: list[SplitPiece] = []
    pos = 0
    text_len = len(text)
    while pos < text_len:
        limit = first_max_size if not pieces else max_chunk_size
        end = min(pos + limit, text_len)
        piece_text = text[pos:end]
        if piece_text.strip():
            pieces.append(
                SplitPiece(
                    start_char=base_offset + pos,
                    end_char=base_offset + end,
                    text=piece_text,
                    fallback="char",
                )
            )
        if end == text_len:
            break
        effective_overlap = min(overlap, limit - 1) if limit > 1 else 0
        pos = end - effective_overlap
    return pieces


def _select_overlap_start_index(
    spans: Sequence[tuple[int, int]],
    start_idx: int,
    end_idx: int,
    *,
    overlap: int,
    max_chunk_size: int,
) -> int:
    """Compute the earliest span index to carry into the next chunk when overlap > 0.

    Guarantees strict forward progress (returned index > ``start_idx``) and ensures
    the carried suffix plus the next span fits within ``max_chunk_size``.
    """
    if overlap <= 0 or end_idx >= len(spans):
        return end_idx

    prev_end = spans[end_idx - 1][1]
    next_end = spans[end_idx][1]
    candidate = end_idx
    while candidate - 1 > start_idx:
        trial_start = spans[candidate - 1][0]
        overlap_len = prev_end - trial_start
        combined_with_next = next_end - trial_start
        if overlap_len <= overlap and combined_with_next <= max_chunk_size:
            candidate -= 1
        else:
            break
    return candidate


def _split_recursive(
    text: str,
    *,
    base_offset: int,
    max_chunk_size: int,
    first_max_size: int,
    overlap: int,
    level_index: int,
) -> list[SplitPiece]:
    """Recursively split an oversized text slice following the fallback priority chain.

    Algorithm:
        1. Attempt to partition ``text`` into atomic spans at ``FALLBACK_LEVELS[level_index]``
           (``line`` -> ``sentence`` -> ``word`` -> ``char``).
        2. If this level cannot partition ``text``, recurse directly to ``level_index + 1``.
        3. Otherwise, greedily pack consecutive spans up to the current piece budget
           (``first_max_size`` for the very first piece so an attached heading fits,
           then ``max_chunk_size`` for all subsequent pieces).
        4. If a single atomic span still exceeds its budget, recursively split only
           that span at ``level_index + 1``.

    Complexity:
        At most 4 priority levels, each performing linear scanning and greedy packing
        over its substring, yielding O(L) time and O(L) space for a paragraph of length L.
    """
    level = FALLBACK_LEVELS[level_index]
    if level == "char":
        return _char_split_pieces(
            text,
            base_offset=base_offset,
            max_chunk_size=max_chunk_size,
            first_max_size=first_max_size,
            overlap=overlap,
        )

    if level == "line":
        spans = _meaningful_line_spans(text)
    elif level == "sentence":
        spans = _sentence_spans(text)
    else:
        spans = _word_spans(text)

    if len(spans) < 2:
        return _split_recursive(
            text,
            base_offset=base_offset,
            max_chunk_size=max_chunk_size,
            first_max_size=first_max_size,
            overlap=overlap,
            level_index=level_index + 1,
        )

    pieces: list[SplitPiece] = []
    idx = 0
    total_spans = len(spans)
    while idx < total_spans:
        limit = first_max_size if not pieces else max_chunk_size
        span_start, span_end = spans[idx]

        # Single atomic span exceeds the current limit: delegate only this span downward.
        if (span_end - span_start) > limit:
            sub_pieces = _split_recursive(
                text[span_start:span_end],
                base_offset=base_offset + span_start,
                max_chunk_size=max_chunk_size,
                first_max_size=limit,
                overlap=overlap,
                level_index=level_index + 1,
            )
            pieces.extend(sub_pieces)
            idx += 1
            continue

        # Greedily accumulate consecutive spans using original offsets so internal
        # spacing and punctuation remain verbatim.
        group_start_idx = idx
        group_end_idx = idx + 1
        while group_end_idx < total_spans:
            candidate_end = spans[group_end_idx][1]
            if (candidate_end - span_start) <= limit:
                group_end_idx += 1
            else:
                break

        piece_start = spans[group_start_idx][0]
        piece_end = spans[group_end_idx - 1][1]
        pieces.append(
            SplitPiece(
                start_char=base_offset + piece_start,
                end_char=base_offset + piece_end,
                text=text[piece_start:piece_end],
                fallback=level,
            )
        )

        if group_end_idx >= total_spans:
            break
        idx = _select_overlap_start_index(
            spans,
            group_start_idx,
            group_end_idx,
            overlap=overlap,
            max_chunk_size=max_chunk_size,
        )

    return pieces


def split_oversized_paragraph(
    text: str,
    max_chunk_size: int,
    *,
    base_offset: int = 0,
    first_max_size: int | None = None,
    overlap: int = DEFAULT_V2_OVERLAP,
) -> list[SplitPiece]:
    """Split a paragraph longer than ``max_chunk_size`` using the recursive hierarchy.

    Args:
        text: Oversized paragraph text.
        max_chunk_size: Maximum character length allowed for each emitted piece.
        base_offset: Character offset of ``text`` within its parent page's cleaned text.
        first_max_size: Optional tighter limit for the first emitted piece (used when
            attaching a preceding heading to the opening piece of an oversized paragraph).
        overlap: Optional character overlap between consecutive pieces (default: 0).

    Returns:
        Ordered list of ``SplitPiece`` slices, each guaranteed ``len(text) <= max_chunk_size``.
    """
    validate_window(max_chunk_size, overlap)
    resolved_first = max_chunk_size if first_max_size is None else first_max_size
    if not 1 <= resolved_first <= max_chunk_size:
        raise ValueError("first_max_size must be between 1 and max_chunk_size")
    if len(text) <= resolved_first:
        return [
            SplitPiece(
                start_char=base_offset,
                end_char=base_offset + len(text),
                text=text,
                fallback="none",
            )
        ]
    return _split_recursive(
        text,
        base_offset=base_offset,
        max_chunk_size=max_chunk_size,
        first_max_size=resolved_first,
        overlap=overlap,
        level_index=0,
    )


# ---------------------------------------------------------------------------
# V2 Greedy Paragraph Packing and Metadata Assembly
# ---------------------------------------------------------------------------


def _joined_length(paragraphs: Sequence[ParagraphSpan]) -> int:
    """Return total character length of ``paragraphs`` joined with ``\\n\\n``."""
    if not paragraphs:
        return 0
    return sum(len(p.text) for p in paragraphs) + len(PARAGRAPH_SEPARATOR) * (len(paragraphs) - 1)


def _should_flush_before_heading(
    buffer: Sequence[ParagraphSpan],
    paragraphs: Sequence[ParagraphSpan],
    index: int,
    chunk_size: int,
) -> bool:
    """Return True if starting a heading here would orphan it from its following content.

    Looks ahead past any consecutive headings to find the first body paragraph.
    If the current non-empty buffer cannot hold both the heading run and that body
    paragraph (or if the body paragraph itself is oversized), flush the buffer now
    so the heading starts the next chunk alongside its content.
    """
    if not buffer or not is_heading(paragraphs[index].text):
        return False

    # If the buffer already consists solely of headings, keep consecutive headings together.
    if all(is_heading(item.text) for item in buffer):
        return False

    lookahead = index
    while lookahead < len(paragraphs) and is_heading(paragraphs[lookahead].text):
        lookahead += 1

    # Trailing heading at the very end of the page has no following content on this page.
    if lookahead >= len(paragraphs):
        return False

    next_body = paragraphs[lookahead]
    if len(next_body.text) > chunk_size:
        return True

    combined = [*buffer, *paragraphs[index : lookahead + 1]]
    return _joined_length(combined) > chunk_size


def _make_v2_chunk(
    *,
    document_name: str,
    page_number: int,
    text: str,
    start_char: int,
    end_char: int,
    paragraphs: Sequence[ParagraphSpan],
    split_fallback: str | None,
) -> ChunkRecord:
    """Construct a V2 chunk record with deterministic ID and paragraph-level provenance.

    ``chunk_id`` is computed strictly from content, position, and strategy/version
    BEFORE wiring ``prev_chunk_id``/``next_chunk_id`` so neighbor links never create
    circular hash dependencies.
    """
    paragraph_ids = [p.paragraph_id for p in paragraphs]
    paragraph_source_pages = {p.paragraph_id: list(p.source_pages) for p in paragraphs}
    source_pages = sorted({pg for p in paragraphs for pg in p.source_pages})

    identity = json.dumps(
        [
            VERSION_V2,
            STRATEGY_RECURSIVE,
            document_name,
            page_number,
            start_char,
            end_char,
            text,
        ]
    )
    return {
        "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
        "document_name": document_name,
        "page_number": page_number,
        "text": text,
        "start_char": start_char,
        "end_char": end_char,
        "paragraph_ids": paragraph_ids,
        "source_pages": source_pages,
        "paragraph_source_pages": paragraph_source_pages,
        "strategy": STRATEGY_RECURSIVE,
        "strategy_version": VERSION_V2,
        "split_fallback": split_fallback,
        "prev_chunk_id": None,
        "next_chunk_id": None,
    }


def _carry_paragraph_overlap(
    flushed: Sequence[ParagraphSpan],
    next_paragraph: ParagraphSpan,
    *,
    chunk_size: int,
    overlap: int,
) -> list[ParagraphSpan]:
    """Carry trailing paragraphs from a flushed chunk into the next chunk when overlap > 0."""
    if overlap <= 0 or len(flushed) <= 1:
        return []

    carried: list[ParagraphSpan] = []
    # Leave out flushed[0] so the next chunk always advances strictly forward.
    for para in reversed(flushed[1:]):
        trial = [para, *carried]
        if _joined_length(trial) <= overlap and _joined_length([*trial, next_paragraph]) <= chunk_size:
            carried = trial
        else:
            break
    return carried


def _chunk_single_page_v2(
    page: dict,
    *,
    chunk_size: int,
    overlap: int,
) -> tuple[list[ChunkRecord], int]:
    """Pack paragraphs and recursively split oversized paragraphs for one page.

    Time complexity: O(N_page); space complexity: O(N_page).
    """
    document_name = page["document_name"]
    page_number = page["page_number"]
    paragraphs = _extract_page_paragraph_spans(page)
    if not paragraphs:
        return [], 0

    chunks: list[ChunkRecord] = []
    buffer: list[ParagraphSpan] = []
    oversized_count = 0

    def flush_buffer() -> list[ParagraphSpan]:
        flushed = list(buffer)
        buffer.clear()
        if not flushed:
            return []
        chunk_text_value = PARAGRAPH_SEPARATOR.join(p.text for p in flushed)
        chunks.append(
            _make_v2_chunk(
                document_name=document_name,
                page_number=page_number,
                text=chunk_text_value,
                start_char=flushed[0].start_char,
                end_char=flushed[-1].end_char,
                paragraphs=flushed,
                split_fallback=None,
            )
        )
        return flushed

    # Minimum room required to attach a preceding heading to the opening piece of an
    # oversized paragraph without forcing pathologically tiny first slices.
    min_attached_body = min(100, max(1, chunk_size // 2))

    for idx, para in enumerate(paragraphs):
        if len(para.text) > chunk_size:
            oversized_count += 1
            heading_prefix: list[ParagraphSpan] = []
            first_limit = chunk_size

            # Keep a buffered heading run attached to the opening slice of the oversized
            # paragraph whenever enough room remains for meaningful opening body text.
            if buffer and all(is_heading(item.text) for item in buffer):
                candidate_limit = chunk_size - _joined_length(buffer) - len(PARAGRAPH_SEPARATOR)
                if candidate_limit >= min_attached_body:
                    heading_prefix = list(buffer)
                    buffer.clear()
                    first_limit = candidate_limit
                else:
                    flush_buffer()
            elif buffer:
                flush_buffer()

            pieces = split_oversized_paragraph(
                para.text,
                chunk_size,
                base_offset=para.start_char,
                first_max_size=first_limit,
                overlap=overlap,
            )
            for piece_idx, piece in enumerate(pieces):
                if piece_idx == 0 and heading_prefix:
                    prefix_text = PARAGRAPH_SEPARATOR.join(p.text for p in heading_prefix)
                    combined_text = f"{prefix_text}{PARAGRAPH_SEPARATOR}{piece.text}"
                    chunks.append(
                        _make_v2_chunk(
                            document_name=document_name,
                            page_number=page_number,
                            text=combined_text,
                            start_char=heading_prefix[0].start_char,
                            end_char=piece.end_char,
                            paragraphs=[*heading_prefix, para],
                            split_fallback=piece.fallback,
                        )
                    )
                else:
                    chunks.append(
                        _make_v2_chunk(
                            document_name=document_name,
                            page_number=page_number,
                            text=piece.text,
                            start_char=piece.start_char,
                            end_char=piece.end_char,
                            paragraphs=[para],
                            split_fallback=piece.fallback,
                        )
                    )
            continue

        if _should_flush_before_heading(buffer, paragraphs, idx, chunk_size):
            flush_buffer()

        if buffer and _joined_length([*buffer, para]) > chunk_size:
            flushed = flush_buffer()
            carried = _carry_paragraph_overlap(
                flushed,
                para,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            buffer.extend(carried)

        buffer.append(para)

    flush_buffer()
    return chunks, oversized_count


def _link_neighbor_chunks(chunks: list[ChunkRecord]) -> None:
    """Wire ``prev_chunk_id`` and ``next_chunk_id`` across consecutive chunks per source.

    These links enable future retrieval-time context window expansion (neighbor
    expansion)—fetching surrounding chunks on demand instead of duplicating text
    via fixed character overlap.

    Runs in O(M) time and O(1) extra space after chunk IDs are finalized.
    """
    for left, right in pairwise(chunks):
        left_owner = left.get("source_id") or left["document_name"]
        right_owner = right.get("source_id") or right["document_name"]
        if left_owner == right_owner:
            left["next_chunk_id"] = right["chunk_id"]
            right["prev_chunk_id"] = left["chunk_id"]


# ---------------------------------------------------------------------------
# AA-002 Shared Block Chunking (PDF, Saved HTML, Timed SRT)
# ---------------------------------------------------------------------------


def _block_boundary_changed(
    previous: TextBlock,
    current: TextBlock,
    *,
    max_srt_gap_ms: int,
) -> bool:
    """Return True when ``current`` starts a new natural unit that must not merge with ``previous``."""
    if previous["source_id"] != current["source_id"] or previous["source_type"] != current["source_type"]:
        return True

    source_type = current["source_type"]
    prev_loc = previous["location"]
    curr_loc = current["location"]

    if source_type == SOURCE_TYPE_PDF:
        return prev_loc.get("page_number") != curr_loc.get("page_number")

    if source_type == SOURCE_TYPE_HTML:
        prev_section = prev_loc.get("section_path") or [prev_loc.get("section")]
        curr_section = curr_loc.get("section_path") or [curr_loc.get("section")]
        return prev_section != curr_section

    if source_type == SOURCE_TYPE_SRT:
        prev_end = prev_loc.get("end_ms")
        curr_start = curr_loc.get("start_ms")
        if type(prev_end) is int and type(curr_start) is int:
            return (curr_start - prev_end) > max_srt_gap_ms
        return False

    return False


def _make_block_chunk(
    *,
    source: SourceDocument,
    blocks: Sequence[TextBlock],
    locations: Sequence[SourceLocation],
    text: str,
    chunk_index: int,
    split_fallback: str | None,
    split_piece_index: int | None = None,
) -> ChunkRecord:
    """Build a deterministic multi-format chunk carrying all contributing locations."""
    source_id = source["source_id"]
    source_type = source["source_type"]
    title = source["title"]
    document_name = source["document_name"]
    canonical_url = source.get("canonical_url")
    location_list: list[SourceLocation] = [dict(loc) for loc in locations]  # type: ignore[misc]
    block_ids = [block["block_id"] for block in blocks]

    identity_payload: list[object] = [
        VERSION_AA002,
        source_type,
        source_id,
        location_list,
        text,
    ]
    if split_piece_index is not None:
        identity_payload.append(split_piece_index)
    identity = json.dumps(identity_payload, sort_keys=True, ensure_ascii=False)

    chunk: ChunkRecord = {
        "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
        "document_name": document_name,
        "text": text,
        "source_id": source_id,
        "source_type": source_type,
        "title": title,
        "block_ids": block_ids,
        "locations": location_list,
        "citation": format_citation(
            title=title,
            source_type=source_type,
            locations=location_list,
            canonical_url=canonical_url,
        ),
        "chunk_index": chunk_index,
        "strategy": STRATEGY_BLOCKS,
        "strategy_version": VERSION_AA002,
        "split_fallback": split_fallback,
        "prev_chunk_id": None,
        "next_chunk_id": None,
    }
    if canonical_url is not None:
        chunk["canonical_url"] = canonical_url

    if source_type == SOURCE_TYPE_PDF and location_list:
        first_loc = location_list[0]
        last_loc = location_list[-1]
        if first_loc["kind"] == SOURCE_TYPE_PDF and last_loc["kind"] == SOURCE_TYPE_PDF:
            chunk["page_number"] = first_loc["page_number"]
            chunk["start_char"] = first_loc["start_char"]
            chunk["end_char"] = last_loc["end_char"]
            chunk["source_pages"] = sorted(
                {loc["page_number"] for loc in location_list if loc["kind"] == SOURCE_TYPE_PDF}
            )

    return chunk


def chunk_source_document(
    source: SourceDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_V2_OVERLAP,
    max_srt_gap_ms: int = DEFAULT_SRT_GAP_MS,
) -> list[ChunkRecord]:
    """Pack ordered ``TextBlock``s from any supported source into coherent chunks.

    Preserves natural source boundaries (PDF pages, HTML sections, and large SRT
    timestamp pauses) while retaining every contributing block location on each chunk.
    Oversized single blocks reuse ``split_oversized_paragraph``.
    """
    validate_window(chunk_size, overlap)
    if max_srt_gap_ms < 0:
        raise ValueError("max_srt_gap_ms must be non-negative")
    validated = validate_source_document(source)
    blocks = validated["blocks"]
    if not blocks:
        return []

    separator = (
        SRT_CUE_SEPARATOR
        if validated["source_type"] == SOURCE_TYPE_SRT
        else PARAGRAPH_SEPARATOR
    )

    def joined_block_len(items: Sequence[TextBlock]) -> int:
        if not items:
            return 0
        return sum(len(item["text"]) for item in items) + len(separator) * (len(items) - 1)

    chunks: list[ChunkRecord] = []
    buffer: list[TextBlock] = []

    def flush_buffer() -> list[TextBlock]:
        flushed = list(buffer)
        buffer.clear()
        if not flushed:
            return []
        text = separator.join(item["text"] for item in flushed)
        locations = [item["location"] for item in flushed]
        chunks.append(
            _make_block_chunk(
                source=validated,
                blocks=flushed,
                locations=locations,
                text=text,
                chunk_index=len(chunks),
                split_fallback=None,
            )
        )
        return flushed

    for block in blocks:
        if buffer and _block_boundary_changed(
            buffer[-1],
            block,
            max_srt_gap_ms=max_srt_gap_ms,
        ):
            flush_buffer()

        if len(block["text"]) > chunk_size:
            flush_buffer()
            base_offset = (
                block["location"]["start_char"]
                if block["location"]["kind"] == SOURCE_TYPE_PDF
                else 0
            )
            pieces = split_oversized_paragraph(
                block["text"],
                chunk_size,
                base_offset=base_offset,
                overlap=overlap,
            )
            for piece_idx, piece in enumerate(pieces):
                if block["location"]["kind"] == SOURCE_TYPE_PDF:
                    piece_loc: PdfLocation = {
                        "kind": "pdf",
                        "page_number": block["location"]["page_number"],
                        "start_char": piece.start_char,
                        "end_char": piece.end_char,
                    }
                    if "chapter" in block["location"]:
                        piece_loc["chapter"] = block["location"]["chapter"]
                    piece_locations: list[SourceLocation] = [piece_loc]
                else:
                    piece_locations = [dict(block["location"])]  # type: ignore[list-item]
                chunks.append(
                    _make_block_chunk(
                        source=validated,
                        blocks=[block],
                        locations=piece_locations,
                        text=piece.text,
                        chunk_index=len(chunks),
                        split_fallback=piece.fallback,
                        split_piece_index=piece_idx,
                    )
                )
            continue

        if buffer and joined_block_len([*buffer, block]) > chunk_size:
            flushed = flush_buffer()
            if overlap > 0 and len(flushed) > 1:
                carried: list[TextBlock] = []
                for prev_block in reversed(flushed[1:]):
                    trial = [prev_block, *carried]
                    if (
                        joined_block_len(trial) <= overlap
                        and joined_block_len([*trial, block]) <= chunk_size
                    ):
                        carried = trial
                    else:
                        break
                buffer.extend(carried)

        buffer.append(block)

    flush_buffer()
    _link_neighbor_chunks(chunks)
    return chunks


def chunk_pages_recursive_with_stats(
    pages: Iterable[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_V2_OVERLAP,
) -> tuple[list[ChunkRecord], int]:
    """V2 strategy: greedy paragraph packing with recursive oversized splitting.

    Returns:
        Tuple of ``(chunks, oversized_paragraph_count)``.

    Time complexity: O(N) across total characters; space complexity: O(N).
    """
    validate_window(chunk_size, overlap)
    validated_pages = validate_page_records(pages)

    all_chunks: list[ChunkRecord] = []
    total_oversized = 0
    for page in validated_pages:
        page_chunks, oversized_count = _chunk_single_page_v2(
            page,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(page_chunks)
        total_oversized += oversized_count

    _link_neighbor_chunks(all_chunks)
    return all_chunks, total_oversized


def chunk_pages_recursive(
    pages: Iterable[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_V2_OVERLAP,
) -> list[ChunkRecord]:
    """V2 strategy convenience wrapper returning only the generated chunk records."""
    chunks, _ = chunk_pages_recursive_with_stats(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return chunks


# ---------------------------------------------------------------------------
# Observability, Evaluation Comparison, and Formatting
# ---------------------------------------------------------------------------


def compute_chunking_metrics(
    chunks: Sequence[ChunkRecord],
    *,
    oversized_paragraphs: int = 0,
) -> ChunkingMetrics:
    """Compute length percentiles, small-chunk counts, and fallback counts for chunks."""
    lengths = sorted(len(chunk["text"]) for chunk in chunks)
    total = len(lengths)

    fallback_counter: Counter[str] = Counter()
    for chunk in chunks:
        fallback = chunk.get("split_fallback")
        key = fallback if fallback else "none"
        fallback_counter[key] += 1

    fallback_counts = {
        "none": fallback_counter["none"],
        **{level: fallback_counter[level] for level in FALLBACK_LEVELS},
    }

    if total == 0:
        return ChunkingMetrics(
            total_chunks=0,
            min_chars=0,
            avg_chars=0.0,
            median_chars=0.0,
            p90_chars=0.0,
            p95_chars=0.0,
            max_chars=0,
            small_chunks_below_100=0,
            oversized_paragraphs=oversized_paragraphs,
            fallback_counts=fallback_counts,
        )

    return ChunkingMetrics(
        total_chunks=total,
        min_chars=lengths[0],
        avg_chars=sum(lengths) / total,
        median_chars=compute_percentile(lengths, 50.0),
        p90_chars=compute_percentile(lengths, 90.0),
        p95_chars=compute_percentile(lengths, 95.0),
        max_chars=lengths[-1],
        small_chunks_below_100=sum(1 for length in lengths if length < SMALL_CHUNK_THRESHOLD),
        oversized_paragraphs=oversized_paragraphs,
        fallback_counts=fallback_counts,
    )


def format_v2_summary(
    v2_metrics: ChunkingMetrics,
    v1_metrics: ChunkingMetrics,
    *,
    v2_chunk_size: int,
    v2_overlap: int,
    v1_chunk_size: int,
    v1_overlap: int,
) -> str:
    """Format V2 observability statistics and a side-by-side V1 vs. V2 comparison."""
    fb = v2_metrics.fallback_counts
    lines = [
        "=== V2 Recursive Chunking Summary ===",
        f"Total chunks: {v2_metrics.total_chunks:,}",
        (
            "Character lengths (min / avg / median / P90 / P95 / max): "
            f"{v2_metrics.min_chars:,} / {v2_metrics.avg_chars:,.2f} / "
            f"{v2_metrics.median_chars:,.2f} / {v2_metrics.p90_chars:,.2f} / "
            f"{v2_metrics.p95_chars:,.2f} / {v2_metrics.max_chars:,}"
        ),
        f"Oversized paragraphs requiring splitting: {v2_metrics.oversized_paragraphs:,}",
        (
            "Fallback strategy usage (chunks): "
            f"intact={fb['none']:,}, line={fb['line']:,}, sentence={fb['sentence']:,}, "
            f"word={fb['word']:,}, char={fb['char']:,}"
        ),
        f"Chunks below {SMALL_CHUNK_THRESHOLD} characters: {v2_metrics.small_chunks_below_100:,}",
        "",
        "=== V1 vs V2 Comparison (same input) ===",
        (
            f"{'Metric':<28} "
            f"{f'V1 fixed ({v1_chunk_size}/{v1_overlap})':>20} "
            f"{f'V2 recursive ({v2_chunk_size}/{v2_overlap})':>22}"
        ),
        f"{'-' * 28} {'-' * 20} {'-' * 22}",
        f"{'Total chunks':<28} {v1_metrics.total_chunks:>20,} {v2_metrics.total_chunks:>22,}",
        f"{'Min length (chars)':<28} {v1_metrics.min_chars:>20,} {v2_metrics.min_chars:>22,}",
        f"{'Average length (chars)':<28} {v1_metrics.avg_chars:>20,.2f} {v2_metrics.avg_chars:>22,.2f}",
        f"{'Median / P50 (chars)':<28} {v1_metrics.median_chars:>20,.2f} {v2_metrics.median_chars:>22,.2f}",
        f"{'P90 length (chars)':<28} {v1_metrics.p90_chars:>20,.2f} {v2_metrics.p90_chars:>22,.2f}",
        f"{'P95 length (chars)':<28} {v1_metrics.p95_chars:>20,.2f} {v2_metrics.p95_chars:>22,.2f}",
        f"{'Max length (chars)':<28} {v1_metrics.max_chars:>20,} {v2_metrics.max_chars:>22,}",
        (
            f"{f'Chunks < {SMALL_CHUNK_THRESHOLD} chars':<28} "
            f"{v1_metrics.small_chunks_below_100:>20,} "
            f"{v2_metrics.small_chunks_below_100:>22,}"
        ),
    ]
    return "\n".join(lines)


def format_v2_page_inspection(chunks: Sequence[ChunkRecord], page_number: int) -> str:
    """Format full text and complete metadata for every V2 chunk on ``page_number``."""
    selected = [chunk for chunk in chunks if chunk["page_number"] == page_number]
    if not selected:
        return f"\nNo chunks for page {page_number}."

    lines: list[str] = []
    for name, group in groupby(selected, key=lambda chunk: chunk["document_name"]):
        page_chunks = list(group)
        lines.append(f"\n=== Page {page_number} Inspection ({name}) — {len(page_chunks)} chunk(s) ===")
        for index, chunk in enumerate(page_chunks, start=1):
            lines.extend(
                [
                    f"\n--- Chunk {index} ({len(chunk['text']):,} chars) ---",
                    f"chunk_id: {chunk['chunk_id']}",
                    f"strategy: {chunk.get('strategy')} ({chunk.get('strategy_version')}) | split_fallback: {chunk.get('split_fallback')}",
                    f"offsets: [{chunk['start_char']}:{chunk['end_char']}]",
                    f"paragraph_ids: {chunk.get('paragraph_ids')}",
                    f"source_pages: {chunk.get('source_pages')}",
                    f"paragraph_source_pages: {chunk.get('paragraph_source_pages')}",
                    f"prev_chunk_id: {chunk.get('prev_chunk_id')}",
                    f"next_chunk_id: {chunk.get('next_chunk_id')}",
                    "text:",
                    chunk["text"],
                ]
            )
    return "\n".join(lines)


def print_summary(chunks: list[ChunkRecord], page_number: int | None) -> None:
    """Print V1 fixed-window chunking summary and optional page inspection."""
    lengths = [len(chunk["text"]) for chunk in chunks]
    average = sum(lengths) / len(lengths) if lengths else 0
    print(f"Total chunks: {len(chunks)}")
    print(
        f"Character lengths (min/avg/max): "
        f"{min(lengths, default=0)} / {average:.2f} / {max(lengths, default=0)}"
    )
    if page_number is None:
        return

    selected = [chunk for chunk in chunks if chunk["page_number"] == page_number]
    if not selected:
        print(f"No chunks for page {page_number}.")
    for name, group in groupby(selected, key=lambda chunk: chunk["document_name"]):
        page_chunks = list(group)
        print(f"{name}, page {page_number}")
        for index, chunk in enumerate(page_chunks, start=1):
            start, end = chunk["start_char"], chunk["end_char"]
            print(f"  Chunk {index} [{start}:{end}] ({end - start} chars): {chunk['text']!r}")
        for index, (left, right) in enumerate(pairwise(page_chunks), start=1):
            shared_length = max(0, left["end_char"] - right["start_char"])
            shared_text = right["text"][:shared_length]
            print(
                f"  Shared by chunks {index} and {index + 1} "
                f"({shared_length} chars): {shared_text!r}"
            )


# ---------------------------------------------------------------------------
# CLI Orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser preserving V1 defaults and supporting V2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages_path", type=Path, help="Path to saved page records (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="Path for chunk records (JSON)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    parser.add_argument(
        "--strategy",
        choices=(STRATEGY_FIXED, STRATEGY_RECURSIVE),
        default=STRATEGY_FIXED,
        help=(
            "Chunking strategy: 'fixed' (V1 baseline, default) or "
            "'recursive' (V2 structure-aware paragraph packing)"
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum chunk length in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help=(
            f"Character overlap between chunks (default: {DEFAULT_V1_OVERLAP} for fixed, "
            f"{DEFAULT_V2_OVERLAP} for recursive)"
        ),
    )
    parser.add_argument("--page", type=int, help="Inspect chunks on this 1-based page number")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate loading pages, running the chosen chunking strategy, saving, and reporting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.page is not None and args.page < 1:
        parser.error("--page must be greater than 0")

    overlap = (
        args.overlap
        if args.overlap is not None
        else (DEFAULT_V2_OVERLAP if args.strategy == STRATEGY_RECURSIVE else DEFAULT_V1_OVERLAP)
    )

    try:
        input_path = args.pages_path.expanduser()
        output_path = args.output.expanduser()
        with input_path.open(encoding="utf-8") as source:
            payload = json.load(source)

        is_source_document = isinstance(payload, dict) and "source_type" in payload and "blocks" in payload
        if is_source_document:
            block_overlap = args.overlap if args.overlap is not None else DEFAULT_V2_OVERLAP
            chunks = chunk_source_document(
                payload,
                chunk_size=args.chunk_size,
                overlap=block_overlap,
            )
            oversized_count = 0
        elif isinstance(payload, list):
            pages = payload
            if args.strategy == STRATEGY_RECURSIVE:
                chunks, oversized_count = chunk_pages_recursive_with_stats(
                    pages,
                    chunk_size=args.chunk_size,
                    overlap=overlap,
                )
            else:
                chunks = chunk_pages(pages, args.chunk_size, overlap)
                oversized_count = 0
        else:
            raise ValueError("Expected a JSON array of page records or a normalized SourceDocument object")

        write_json(output_path, chunks, source=input_path, overwrite=args.overwrite)
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved chunks to {output_path}")
    if is_source_document:
        lengths = [len(chunk["text"]) for chunk in chunks]
        average = sum(lengths) / len(lengths) if lengths else 0
        print(f"Source type: {payload['source_type']} | Title: {payload['title']}")
        print(f"Total chunks: {len(chunks)}")
        print(
            f"Character lengths (min/avg/max): "
            f"{min(lengths, default=0)} / {average:.2f} / {max(lengths, default=0)}"
        )
    elif args.strategy == STRATEGY_RECURSIVE:
        # Compute V1 baseline on the same input (with standard V1 overlap) for direct comparison.
        v1_overlap = min(DEFAULT_V1_OVERLAP, max(0, args.chunk_size - 1))
        v1_chunks = chunk_pages(pages, chunk_size=args.chunk_size, overlap=v1_overlap)
        v1_metrics = compute_chunking_metrics(v1_chunks)
        v2_metrics = compute_chunking_metrics(chunks, oversized_paragraphs=oversized_count)
        print(
            format_v2_summary(
                v2_metrics,
                v1_metrics,
                v2_chunk_size=args.chunk_size,
                v2_overlap=overlap,
                v1_chunk_size=args.chunk_size,
                v1_overlap=v1_overlap,
            )
        )
        if args.page is not None:
            print(format_v2_page_inspection(chunks, args.page))
    else:
        print_summary(chunks, args.page)


if __name__ == "__main__":
    main()
