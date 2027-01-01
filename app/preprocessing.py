"""Preprocess extracted PDF page records before chunking.

Stages applied without mutating the original extracted records:
1. Boundary header/footer template detection and removal.
2. Worksheet blank, excessive underscore, and whitespace cleanup.
3. Exact duplicate paragraph deduplication (retaining all source page
   references) and near-duplicate paragraph flagging (kept unchanged).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import TypedDict

from app.cli import write_json

DEFAULT_BOUNDARY_LINES = 3
DEFAULT_TEMPLATE_THRESHOLD = 0.60
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.85
DEFAULT_MIN_PARAGRAPH_CHARS = 20

_PAGE_OF_TOTAL_RE = re.compile(r"\bpage\s+\d+\s*(?:of|/)\s*\d+\b", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"\bpage\s+\d+\b", re.IGNORECASE)
_STANDALONE_PAGE_ABBR_RE = re.compile(r"^(?:p|pg)\.?\s*\d+$", re.IGNORECASE)
_STANDALONE_FRACTION_RE = re.compile(r"^\d+\s*(?:of|/)\s*\d+$", re.IGNORECASE)
_STANDALONE_DECORATED_PAGE_RE = re.compile(r"^[-–—]\s*\d+\s*[-–—]$")
_STANDALONE_NUMBER_RE = re.compile(r"^\d+$")
_TRACK_NUMBER_RE = re.compile(r"\btrack\s+\d+\b", re.IGNORECASE)

_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_INLINE_UNDERSCORES_RE = re.compile(r"[ \t]*_{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")


class TemplateMatch(TypedDict):
    """Summary of one confirmed header/footer boundary template."""

    pattern: str
    page_count: int
    total_non_empty_pages: int
    frequency: float
    lines_removed: int


class ExactDuplicateReference(TypedDict):
    """Traceability record for an exact duplicate paragraph group."""

    paragraph_hash: str
    canonical_page: int
    source_pages: list[int]
    occurrence_count: int
    text_preview: str


class NearDuplicateFlag(TypedDict):
    """Manual-review flag for a near-duplicate paragraph kept unchanged."""

    paragraph_hash: str
    matched_page: int
    matched_hash: str
    similarity: float
    text_preview: str
    matched_preview: str


class PreprocessedPageRecord(TypedDict):
    """Cleaned page record compatible with downstream chunking."""

    document_name: str
    page_number: int
    text: str
    needs_inspection: bool
    source_pages: list[int]
    exact_duplicates: list[ExactDuplicateReference]
    removed_exact_duplicates: list[ExactDuplicateReference]
    near_duplicates: list[NearDuplicateFlag]


@dataclass(frozen=True)
class PreprocessingResult:
    """Preprocessed page records alongside observability metrics."""

    pages: list[PreprocessedPageRecord]
    templates: list[TemplateMatch]
    total_pages: int
    non_empty_pages: int
    blank_pages: list[int]
    original_chars: int
    cleaned_chars: int
    chars_removed: int
    header_footer_lines_removed: int
    exact_duplicate_groups: int
    exact_duplicates_removed: int
    near_duplicate_flags: int
    template_threshold: float
    near_duplicate_threshold: float


def _text_preview(text: str, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _validate_parameters(
    *,
    boundary_lines: int,
    template_threshold: float,
    near_duplicate_threshold: float,
    min_paragraph_chars: int,
) -> None:
    if boundary_lines < 1:
        raise ValueError("boundary_lines must be at least 1")
    if not 0.0 < template_threshold <= 1.0:
        raise ValueError("template_threshold must be in (0.0, 1.0]")
    if not 0.0 < near_duplicate_threshold < 1.0:
        raise ValueError("near_duplicate_threshold must be in (0.0, 1.0)")
    if min_paragraph_chars < 1:
        raise ValueError("min_paragraph_chars must be at least 1")


def _validate_pages(pages: Iterable[dict]) -> list[dict]:
    validated: list[dict] = []
    seen_pages: set[tuple[str, int]] = set()
    for index, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            raise ValueError(f"Page record {index} must be a JSON object")
        name = page.get("document_name")
        number = page.get("page_number")
        text = page.get("text")
        if (
            not isinstance(name, str)
            or not name
            or type(number) is not int
            or number < 1
            or not isinstance(text, str)
        ):
            raise ValueError(
                f"Page record {index} requires a document_name, "
                "a positive integer page_number, and text"
            )
        if (name, number) in seen_pages:
            raise ValueError(f"Duplicate page record for {name}, page {number}")
        seen_pages.add((name, number))
        validated.append(page)
    return validated


def normalize_boundary_line(line: str) -> str:
    """Normalize variable page and track numbers for template detection.

    Meaningful chapter headings, section numbers, and step numbers (e.g.,
    ``Chapter 1``, ``Section 2.3``, ``Step 4``, ``1. Overview``) are
    intentionally left untouched.
    """
    normalized = " ".join(line.split())
    if not normalized:
        return ""
    normalized = _PAGE_OF_TOTAL_RE.sub("Page <PAGE> of <TOTAL>", normalized)
    normalized = _PAGE_NUMBER_RE.sub("Page <PAGE>", normalized)
    normalized = _TRACK_NUMBER_RE.sub("Track <TRACK>", normalized)
    if _STANDALONE_PAGE_ABBR_RE.fullmatch(normalized):
        return "Page <PAGE>"
    if _STANDALONE_FRACTION_RE.fullmatch(normalized):
        return "<PAGE> of <TOTAL>"
    if _STANDALONE_DECORATED_PAGE_RE.fullmatch(normalized):
        return "- <PAGE> -"
    if _STANDALONE_NUMBER_RE.fullmatch(normalized):
        return "<PAGE>"
    return normalized


def _is_template_candidate(normalized_line: str) -> bool:
    """Exclude empty or punctuation-only lines (e.g. underscore rules)."""
    return bool(normalized_line) and bool(_HAS_ALNUM_RE.search(normalized_line))


def _boundary_indices(lines: Sequence[str], boundary_lines: int) -> set[int]:
    non_empty = [index for index, line in enumerate(lines) if line.strip()]
    if not non_empty:
        return set()
    return set(non_empty[:boundary_lines]) | set(non_empty[-boundary_lines:])


def remove_header_footer_templates(
    page_texts: Sequence[str],
    *,
    boundary_lines: int = DEFAULT_BOUNDARY_LINES,
    template_threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
) -> tuple[list[str], list[TemplateMatch], int]:
    """Detect recurring boundary templates and strip them only at boundaries.

    Examines the first and last ``boundary_lines`` non-empty lines of each
    page. When confirmed templates are stripped from page boundaries, a follow-up
    pass checks the newly exposed boundary window so stacked headers (such as a
    3-line header followed by a PyMuPDF-extracted ``Page X of Y`` line) are also
    detected, while already-confirmed templates are never removed from page
    interiors.
    """
    page_lines = [text.replace("\r\n", "\n").replace("\r", "\n").splitlines() for text in page_texts]
    non_empty_pages = sum(1 for lines in page_lines if any(line.strip() for line in lines))
    if non_empty_pages < 2:
        return ["\n".join(lines) for lines in page_lines], [], 0

    confirmed_patterns: set[str] = set()
    template_matches: list[TemplateMatch] = []
    total_lines_removed = 0

    while True:
        pattern_page_counts: Counter[str] = Counter()
        for lines in page_lines:
            indices = _boundary_indices(lines, boundary_lines)
            if not indices:
                continue
            seen_on_page: set[str] = set()
            for index in indices:
                pattern = normalize_boundary_line(lines[index])
                if pattern not in confirmed_patterns and _is_template_candidate(pattern):
                    seen_on_page.add(pattern)
            for pattern in seen_on_page:
                pattern_page_counts[pattern] += 1

        new_patterns = {
            pattern: count
            for pattern, count in pattern_page_counts.items()
            if count >= 2 and (count / non_empty_pages) >= template_threshold
        }
        if not new_patterns:
            break

        removed_by_pattern: Counter[str] = Counter()
        for page_idx, lines in enumerate(page_lines):
            indices = _boundary_indices(lines, boundary_lines)
            if not indices:
                continue
            kept_lines: list[str] = []
            for line_idx, line in enumerate(lines):
                if line_idx in indices:
                    pattern = normalize_boundary_line(line)
                    if pattern in new_patterns:
                        removed_by_pattern[pattern] += 1
                        total_lines_removed += 1
                        continue
                kept_lines.append(line)
            page_lines[page_idx] = kept_lines

        confirmed_patterns.update(new_patterns)
        for pattern, count in sorted(
            new_patterns.items(), key=lambda item: (-item[1], item[0])
        ):
            template_matches.append(
                {
                    "pattern": pattern,
                    "page_count": count,
                    "total_non_empty_pages": non_empty_pages,
                    "frequency": round(count / non_empty_pages, 4),
                    "lines_removed": removed_by_pattern[pattern],
                }
            )

    template_matches.sort(key=lambda item: (-item["frequency"], item["pattern"]))
    return ["\n".join(lines) for lines in page_lines], template_matches, total_lines_removed


def clean_page_text(text: str) -> str:
    """Remove worksheet blanks/excessive underscores and normalize whitespace.

    Preserves paragraph boundaries (single blank lines) and meaningful
    punctuation such as smart quotes, dashes, colons, bullets, and ellipses.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\xa0", " ").replace("\x0c", "\n")

    cleaned_lines: list[str] = []
    for line in normalized.splitlines():
        line = _INLINE_UNDERSCORES_RE.sub("", line)
        line = _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(line)

    rebuilt = "\n".join(cleaned_lines)
    rebuilt = _EXCESS_NEWLINES_RE.sub("\n\n", rebuilt)
    return rebuilt.strip()


def split_paragraphs(text: str) -> list[str]:
    """Split cleaned page text into non-empty paragraphs."""
    if not text.strip():
        return []
    return [part.strip() for part in _PARAGRAPH_SPLIT_RE.split(text) if part.strip()]


def normalize_paragraph_for_hash(paragraph: str) -> str:
    """Produce a case- and whitespace-normalized key for paragraph hashing."""
    return " ".join(paragraph.split()).casefold()


def hash_paragraph(paragraph: str) -> str:
    """Compute a deterministic SHA-256 hash of a normalized paragraph."""
    normalized = normalize_paragraph_for_hash(paragraph)
    return sha256(normalized.encode("utf-8")).hexdigest()


def preprocess_pages(
    pages: Iterable[dict],
    *,
    boundary_lines: int = DEFAULT_BOUNDARY_LINES,
    template_threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    min_paragraph_chars: int = DEFAULT_MIN_PARAGRAPH_CHARS,
) -> PreprocessingResult:
    """Run header/footer removal, text cleanup, and duplicate analysis.

    Original input records are never mutated.
    """
    _validate_parameters(
        boundary_lines=boundary_lines,
        template_threshold=template_threshold,
        near_duplicate_threshold=near_duplicate_threshold,
        min_paragraph_chars=min_paragraph_chars,
    )
    validated_pages = _validate_pages(pages)
    original_texts = [page["text"] for page in validated_pages]
    original_chars = sum(len(text) for text in original_texts)
    non_empty_input_pages = sum(1 for text in original_texts if text.strip())

    # Stage 1: Boundary header/footer template detection and removal
    stripped_texts, templates, header_footer_lines_removed = remove_header_footer_templates(
        original_texts,
        boundary_lines=boundary_lines,
        template_threshold=template_threshold,
    )

    # Stage 2: Worksheet blank, excessive underscore, and whitespace cleanup
    cleaned_texts = [clean_page_text(text) for text in stripped_texts]

    # Stage 3a: Exact duplicate paragraph detection using normalized text hashes
    page_paragraphs: list[list[tuple[str, str, str]]] = []
    occurrences_by_hash: dict[str, list[tuple[int, int, str]]] = {}

    for page_idx, (page, text) in enumerate(zip(validated_pages, cleaned_texts)):
        page_number = page["page_number"]
        entries: list[tuple[str, str, str]] = []
        for paragraph in split_paragraphs(text):
            norm = normalize_paragraph_for_hash(paragraph)
            para_hash = sha256(norm.encode("utf-8")).hexdigest()
            entries.append((paragraph, norm, para_hash))
            if len(norm) >= min_paragraph_chars:
                occurrences_by_hash.setdefault(para_hash, []).append(
                    (page_idx, page_number, paragraph)
                )
        page_paragraphs.append(entries)

    exact_ref_by_hash: dict[str, ExactDuplicateReference] = {}
    for para_hash, occs in occurrences_by_hash.items():
        if len(occs) > 1:
            canonical_page = occs[0][1]
            source_pages = sorted({page_num for _, page_num, _ in occs})
            exact_ref_by_hash[para_hash] = {
                "paragraph_hash": para_hash,
                "canonical_page": canonical_page,
                "source_pages": source_pages,
                "occurrence_count": len(occs),
                "text_preview": _text_preview(occs[0][2]),
            }

    seen_exact_hashes: set[str] = set()
    retained_entries_per_page: list[list[tuple[str, str, str]]] = []
    exact_dups_per_page: list[list[ExactDuplicateReference]] = []
    removed_exact_dups_per_page: list[list[ExactDuplicateReference]] = []
    exact_duplicates_removed = 0

    for entries in page_paragraphs:
        kept: list[tuple[str, str, str]] = []
        page_exact_refs: list[ExactDuplicateReference] = []
        page_removed_refs: list[ExactDuplicateReference] = []
        for paragraph, norm, para_hash in entries:
            if para_hash in exact_ref_by_hash:
                ref = exact_ref_by_hash[para_hash]
                if para_hash not in seen_exact_hashes:
                    seen_exact_hashes.add(para_hash)
                    kept.append((paragraph, norm, para_hash))
                    page_exact_refs.append(ref)
                else:
                    exact_duplicates_removed += 1
                    page_removed_refs.append(ref)
            else:
                kept.append((paragraph, norm, para_hash))
        retained_entries_per_page.append(kept)
        exact_dups_per_page.append(page_exact_refs)
        removed_exact_dups_per_page.append(page_removed_refs)

    # Stage 3b: Near-duplicate paragraph flagging using textual similarity
    # Paragraphs are kept unchanged for manual evaluation.
    prior_canonical: list[tuple[int, str, str, str]] = []  # (page_number, hash, norm, preview)
    near_dups_per_page: list[list[NearDuplicateFlag]] = []
    near_duplicate_flags = 0

    for page, entries in zip(validated_pages, retained_entries_per_page):
        page_number = page["page_number"]
        page_flags: list[NearDuplicateFlag] = []
        for paragraph, norm, para_hash in entries:
            if len(norm) < min_paragraph_chars:
                continue
            len_cur = len(norm)
            matcher = SequenceMatcher(None, b=norm)
            best_match: tuple[float, int, str, str] | None = None
            for prev_page, prev_hash, prev_norm, prev_preview in prior_canonical:
                if prev_hash == para_hash:
                    continue
                len_prev = len(prev_norm)
                if (2 * min(len_cur, len_prev)) / (len_cur + len_prev) < near_duplicate_threshold:
                    continue
                matcher.set_seq1(prev_norm)
                if (
                    matcher.real_quick_ratio() < near_duplicate_threshold
                    or matcher.quick_ratio() < near_duplicate_threshold
                ):
                    continue
                similarity = matcher.ratio()
                if similarity >= near_duplicate_threshold and (
                    best_match is None or similarity > best_match[0]
                ):
                    best_match = (similarity, prev_page, prev_hash, prev_preview)

            preview = _text_preview(paragraph)
            if best_match is not None:
                similarity, matched_page, matched_hash, matched_preview = best_match
                page_flags.append(
                    {
                        "paragraph_hash": para_hash,
                        "matched_page": matched_page,
                        "matched_hash": matched_hash,
                        "similarity": round(similarity, 4),
                        "text_preview": preview,
                        "matched_preview": matched_preview,
                    }
                )
                near_duplicate_flags += 1

            prior_canonical.append((page_number, para_hash, norm, preview))
        near_dups_per_page.append(page_flags)

    # Assemble final PreprocessedPageRecord list preserving original order and page numbers
    output_pages: list[PreprocessedPageRecord] = []
    blank_pages: list[int] = []
    for page, entries, exact_refs, removed_refs, near_flags in zip(
        validated_pages,
        retained_entries_per_page,
        exact_dups_per_page,
        removed_exact_dups_per_page,
        near_dups_per_page,
    ):
        page_number = page["page_number"]
        final_text = "\n\n".join(paragraph for paragraph, _, _ in entries)
        needs_inspection = bool(page.get("needs_inspection", False)) or (
            not bool(final_text.strip()) and not removed_refs
        )
        if needs_inspection:
            blank_pages.append(page_number)

        source_pages_set = {page_number}
        for ref in exact_refs:
            source_pages_set.update(ref["source_pages"])

        output_pages.append(
            {
                "document_name": page["document_name"],
                "page_number": page_number,
                "text": final_text,
                "needs_inspection": needs_inspection,
                "source_pages": sorted(source_pages_set),
                "exact_duplicates": exact_refs,
                "removed_exact_duplicates": removed_refs,
                "near_duplicates": near_flags,
            }
        )

    cleaned_chars = sum(len(record["text"]) for record in output_pages)
    return PreprocessingResult(
        pages=output_pages,
        templates=templates,
        total_pages=len(output_pages),
        non_empty_pages=non_empty_input_pages,
        blank_pages=blank_pages,
        original_chars=original_chars,
        cleaned_chars=cleaned_chars,
        chars_removed=original_chars - cleaned_chars,
        header_footer_lines_removed=header_footer_lines_removed,
        exact_duplicate_groups=len(exact_ref_by_hash),
        exact_duplicates_removed=exact_duplicates_removed,
        near_duplicate_flags=near_duplicate_flags,
        template_threshold=template_threshold,
        near_duplicate_threshold=near_duplicate_threshold,
    )


def print_summary(
    result: PreprocessingResult,
    original_pages: Sequence[dict],
    page_number: int | None = None,
) -> None:
    """Print preprocessing observability metrics and optional page inspection."""
    pct_removed = (
        (result.chars_removed / result.original_chars * 100.0)
        if result.original_chars
        else 0.0
    )
    print(
        f"Total pages: {result.total_pages} "
        f"(non-empty input: {result.non_empty_pages}, "
        f"blank/needs inspection after cleanup: {len(result.blank_pages)})"
    )
    if result.blank_pages:
        flagged = ", ".join(str(num) for num in result.blank_pages)
        print(f"Pages needing inspection: {flagged}")

    print(
        f"Detected header/footer templates "
        f"(threshold: {result.template_threshold:.0%}):"
    )
    if not result.templates:
        print("  (none)")
    else:
        for tmpl in result.templates:
            exact_frequency = tmpl["page_count"] / tmpl["total_non_empty_pages"]
            print(
                f"  - {tmpl['pattern']!r}: "
                f"{tmpl['page_count']}/{tmpl['total_non_empty_pages']} pages "
                f"({exact_frequency:.1%}, {tmpl['lines_removed']} lines removed)"
            )

    print(
        f"Characters removed: {result.chars_removed:,} "
        f"({result.original_chars:,} -> {result.cleaned_chars:,}, "
        f"{pct_removed:.1f}% reduction; "
        f"{result.header_footer_lines_removed} header/footer lines removed)"
    )
    print(
        f"Exact duplicate paragraphs: {result.exact_duplicate_groups} groups, "
        f"{result.exact_duplicates_removed} duplicate occurrences removed "
        f"(source page references retained)"
    )
    print(
        f"Near-duplicate paragraphs flagged: {result.near_duplicate_flags} "
        f"(kept unchanged for manual evaluation; "
        f"similarity >= {result.near_duplicate_threshold:.2f})"
    )

    if page_number is None:
        return

    matches = [
        (orig, cleaned)
        for orig, cleaned in zip(original_pages, result.pages)
        if cleaned["page_number"] == page_number
    ]
    if not matches:
        print(f"\nNo page record found for page {page_number}.")
        return

    for orig, cleaned in matches:
        before_text = orig["text"]
        after_text = cleaned["text"]
        delta = len(before_text) - len(after_text)
        print(
            f"\n=== Page {cleaned['page_number']} Inspection "
            f"({cleaned['document_name']}) ==="
        )
        print(
            f"Chars: {len(before_text):,} -> {len(after_text):,} "
            f"(removed {delta:,}) | "
            f"needs_inspection={cleaned['needs_inspection']} | "
            f"source_pages={cleaned['source_pages']}"
        )
        if cleaned["exact_duplicates"]:
            print("Canonical exact duplicates retained on this page:")
            for ref in cleaned["exact_duplicates"]:
                print(
                    f"  - pages={ref['source_pages']} (x{ref['occurrence_count']}): "
                    f"{ref['text_preview']!r}"
                )
        if cleaned["removed_exact_duplicates"]:
            print("Exact duplicates removed from this page:")
            for ref in cleaned["removed_exact_duplicates"]:
                print(
                    f"  - canonical=page {ref['canonical_page']}, "
                    f"source_pages={ref['source_pages']}: {ref['text_preview']!r}"
                )
        if cleaned["near_duplicates"]:
            print("Near-duplicates flagged on this page (kept unchanged):")
            for flag in cleaned["near_duplicates"]:
                print(
                    f"  - sim={flag['similarity']:.3f} vs page {flag['matched_page']}: "
                    f"{flag['text_preview']!r}"
                )
        print("--- BEFORE (original) ---")
        print(before_text if before_text.strip() else "<EMPTY>")
        print("--- AFTER (preprocessed) ---")
        print(after_text if after_text.strip() else "<EMPTY>")


def main() -> None:
    """Run standalone preprocessing from an input JSON file to a separate output JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pages_path",
        type=Path,
        help="Path to extracted page records (JSON)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for preprocessed page records (JSON, must differ from input)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file",
    )
    parser.add_argument(
        "--page",
        type=int,
        help="Inspect before/after text and duplicate metadata for this 1-based page number",
    )
    parser.add_argument(
        "--template-threshold",
        type=float,
        default=DEFAULT_TEMPLATE_THRESHOLD,
        help=(
            "Minimum fraction of non-empty pages for a boundary pattern to be "
            f"treated as a header/footer template (default: {DEFAULT_TEMPLATE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--boundary-lines",
        type=int,
        default=DEFAULT_BOUNDARY_LINES,
        help=(
            "Number of leading and trailing non-empty lines examined per page "
            f"(default: {DEFAULT_BOUNDARY_LINES})"
        ),
    )
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
        help=(
            "Minimum textual similarity ratio to flag near-duplicate paragraphs "
            f"(default: {DEFAULT_NEAR_DUPLICATE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--min-paragraph-chars",
        type=int,
        default=DEFAULT_MIN_PARAGRAPH_CHARS,
        help=(
            "Minimum normalized character length for duplicate detection "
            f"(default: {DEFAULT_MIN_PARAGRAPH_CHARS})"
        ),
    )
    args = parser.parse_args()
    if args.page is not None and args.page < 1:
        parser.error("--page must be greater than 0")

    try:
        input_path = args.pages_path.expanduser()
        output_path = args.output.expanduser()
        with input_path.open(encoding="utf-8") as source:
            pages = json.load(source)
        if not isinstance(pages, list):
            raise ValueError("Expected a JSON array of page records")
        result = preprocess_pages(
            pages,
            boundary_lines=args.boundary_lines,
            template_threshold=args.template_threshold,
            near_duplicate_threshold=args.near_duplicate_threshold,
            min_paragraph_chars=args.min_paragraph_chars,
        )
        write_json(output_path, result.pages, source=input_path, overwrite=args.overwrite)
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved preprocessed pages to {output_path}")
    print_summary(result, pages, args.page)


if __name__ == "__main__":
    main()
