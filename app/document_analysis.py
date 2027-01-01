"""Exploratory Data Analysis (EDA) for preprocessed document structure.

Analyzes paragraph-length distributions in preprocessed page JSON files
(such as ``storage/pages_cleaned.json``) so chunking parameters are chosen
from observed corpus structure rather than arbitrary defaults.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import json
import math
from pathlib import Path
from statistics import pstdev
from typing import TypedDict

from app.cli import write_json
from app.preprocessing import split_paragraphs

DEFAULT_INPUT_PATH = Path("storage/pages_cleaned.json")
# Aligns with the baseline fixed-window chunk size in app/chunking.py (800 chars),
# showing how many paragraphs would still require splitting under a paragraph-first strategy.
DEFAULT_OVER_LENGTH_THRESHOLD = 800
DEFAULT_TOP_LONGEST = 5
DEFAULT_PREVIEW_LIMIT = 160

# Mutually exclusive, collectively exhaustive inclusive ranges covering all non-empty
# paragraph lengths [1, +inf). Each tuple is (display_label, min_chars, max_chars_or_None).
LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1-200", 1, 200),
    ("201-400", 201, 400),
    ("401-600", 401, 600),
    ("601-800", 601, 800),
    ("801-1200", 801, 1200),
    ("1201-2000", 1201, 2000),
    ("Above 2000", 2001, None),
)

PERCENTILE_POINTS: tuple[tuple[str, float], ...] = (
    ("p25", 25.0),
    ("p50", 50.0),
    ("p75", 75.0),
    ("p90", 90.0),
    ("p95", 95.0),
    ("p99", 99.0),
)


class ParagraphRecord(TypedDict):
    """One non-empty paragraph extracted from a preprocessed page."""

    document_name: str
    page_number: int
    paragraph_index: int
    char_count: int
    text: str


class LongestParagraphSummary(TypedDict):
    """Compact summary for one of the longest paragraphs in the document."""

    document_name: str
    page_number: int
    paragraph_index: int
    char_count: int
    preview: str


class DistributionBucket(TypedDict):
    """Frequency count and percentage for one paragraph-length range."""

    label: str
    min_chars: int
    max_chars: int | None
    count: int
    percentage: float


class LengthStatistics(TypedDict):
    """Descriptive statistics over extracted paragraph character lengths."""

    count: int
    min_chars: int
    max_chars: int
    mean_chars: float
    std_dev_chars: float
    percentiles: dict[str, float]
    exceeding_threshold_chars: int
    exceeding_threshold_count: int
    exceeding_threshold_pct: float


class PageInspection(TypedDict):
    """Paragraph breakdown for a single inspected page."""

    document_name: str
    page_number: int
    is_empty: bool
    total_chars: int
    paragraph_count: int
    paragraphs: list[ParagraphRecord]


class DocumentAnalysisReport(TypedDict):
    """Complete EDA summary for a preprocessed document."""

    total_pages: int
    non_empty_pages: int
    empty_page_count: int
    empty_pages: list[int]
    total_paragraphs: int
    statistics: LengthStatistics
    distribution: list[DistributionBucket]
    longest_paragraphs: list[LongestParagraphSummary]


# ---------------------------------------------------------------------------
# 1. File loading and input validation
# ---------------------------------------------------------------------------


def validate_page_records(pages: Iterable[dict]) -> list[dict]:
    """Validate page records match the core schema produced by preprocessing.

    Args:
        pages: Iterable of raw page dictionaries loaded from JSON.

    Returns:
        Validated list of page dictionaries in their original order.

    Raises:
        ValueError: If any record is malformed or duplicates a (document, page) key.
    """
    validated: list[dict] = []
    seen_pages: set[tuple[str, int]] = set()
    for index, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            raise ValueError(f"Page record {index} must be a JSON object")
        document_name = page.get("document_name")
        page_number = page.get("page_number")
        text = page.get("text")
        # Use exact `type(page_number) is int` because `bool` subclasses `int` in Python.
        if (
            not isinstance(document_name, str)
            or not document_name
            or type(page_number) is not int
            or page_number < 1
            or not isinstance(text, str)
        ):
            raise ValueError(
                f"Page record {index} requires a document_name, "
                "a positive integer page_number, and text"
            )
        page_key = (document_name, page_number)
        if page_key in seen_pages:
            raise ValueError(f"Duplicate page record for {document_name}, page {page_number}")
        seen_pages.add(page_key)
        validated.append(page)
    return validated


def load_page_records(path: Path) -> list[dict]:
    """Load and validate preprocessed page records from a JSON file.

    Args:
        path: Path to a JSON array of page records (e.g., ``storage/pages_cleaned.json``).

    Returns:
        Validated list of page dictionaries.

    Raises:
        OSError: If the file cannot be opened or read.
        ValueError: If the JSON payload is not a valid list of page records.
    """
    resolved = path.expanduser()
    with resolved.open(encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, list):
        raise ValueError("Expected a JSON array of page records")
    return validate_page_records(payload)


# ---------------------------------------------------------------------------
# 2. Paragraph extraction
# ---------------------------------------------------------------------------


def extract_page_paragraphs(page: dict) -> list[ParagraphRecord]:
    """Split a single page's text into non-empty paragraphs using blank-line boundaries.

    Reuses ``app.preprocessing.split_paragraphs`` so EDA uses the exact same
    paragraph boundary rule preserved during preprocessing.

    Args:
        page: A validated page dictionary containing ``document_name``,
            ``page_number``, and ``text``.

    Returns:
        Ordered list of non-empty ``ParagraphRecord`` items for the page.
    """
    # Normalize CRLF/CR defensively so blank-line splitting works even on raw inputs.
    normalized_text = page["text"].replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = split_paragraphs(normalized_text)
    return [
        {
            "document_name": page["document_name"],
            "page_number": page["page_number"],
            "paragraph_index": idx,
            "char_count": len(paragraph),
            "text": paragraph,
        }
        for idx, paragraph in enumerate(raw_paragraphs, start=1)
    ]


def extract_paragraphs(pages: Sequence[dict]) -> tuple[list[ParagraphRecord], list[int]]:
    """Extract all non-empty paragraphs across pages and track empty pages separately.

    Empty or whitespace-only paragraphs are ignored; pages yielding zero paragraphs
    are reported in ``empty_pages`` rather than distorting length statistics with zeros.

    Args:
        pages: Sequence of validated page dictionaries.

    Returns:
        Tuple of ``(paragraphs, empty_pages)`` where ``empty_pages`` lists the
        1-based page numbers containing no extractable paragraphs.
    """
    paragraphs: list[ParagraphRecord] = []
    empty_pages: list[int] = []
    for page in pages:
        page_paragraphs = extract_page_paragraphs(page)
        if not page_paragraphs:
            empty_pages.append(page["page_number"])
            continue
        paragraphs.extend(page_paragraphs)
    return paragraphs, empty_pages


# ---------------------------------------------------------------------------
# 3. Statistical calculations
# ---------------------------------------------------------------------------


def compute_percentile(sorted_values: Sequence[int | float], percentile: float) -> float:
    """Compute a percentile using linear interpolation (R-7 / NumPy default method).

    A percentile P_k is the threshold below which roughly k% of observations fall.
    When the continuous rank ``(p / 100) * (n - 1)`` falls between two indices,
    linear interpolation blends the neighboring order statistics so percentiles
    remain smooth and well-defined even for small datasets (including n = 1).

    Args:
        sorted_values: Non-decreasing sequence of numeric observations.
        percentile: Target percentile in the closed interval ``[0.0, 100.0]``.

    Returns:
        Interpolated percentile value, or ``0.0`` when ``sorted_values`` is empty.

    Raises:
        ValueError: If ``percentile`` is outside ``[0.0, 100.0]``.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0.0 and 100.0")
    count = len(sorted_values)
    if count == 0:
        return 0.0
    if count == 1:
        return float(sorted_values[0])

    rank = (percentile / 100.0) * (count - 1)
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)
    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    fraction = rank - lower_index
    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    return float(lower_value + fraction * (upper_value - lower_value))


def calculate_length_statistics(
    lengths: Sequence[int],
    *,
    threshold: int = DEFAULT_OVER_LENGTH_THRESHOLD,
) -> LengthStatistics:
    """Calculate summary statistics, percentiles, and threshold exceedance rate.

    Uses population standard deviation (``pstdev``, dividing by N rather than N-1)
    because we are measuring the complete document corpus rather than estimating an
    unseen population from a sample; it also stays well-defined when N = 1.

    Paragraph lengths in manuals are typically right-skewed (many short headings
    plus occasional long narrative or table blocks), so median (P50) and upper-tail
    percentiles (P90-P99) are reported alongside the arithmetic mean.

    Args:
        lengths: Sequence of positive paragraph character counts.
        threshold: Character length cutoff for reporting oversized paragraphs.

    Returns:
        ``LengthStatistics`` dictionary with all metrics (zeroed when empty).

    Raises:
        ValueError: If ``threshold`` is negative.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    if not lengths:
        return {
            "count": 0,
            "min_chars": 0,
            "max_chars": 0,
            "mean_chars": 0.0,
            "std_dev_chars": 0.0,
            "percentiles": {label: 0.0 for label, _ in PERCENTILE_POINTS},
            "exceeding_threshold_chars": threshold,
            "exceeding_threshold_count": 0,
            "exceeding_threshold_pct": 0.0,
        }

    sorted_lengths = sorted(lengths)
    total = len(sorted_lengths)
    mean_value = sum(sorted_lengths) / total
    std_dev_value = float(pstdev(sorted_lengths))
    percentiles = {
        label: compute_percentile(sorted_lengths, point)
        for label, point in PERCENTILE_POINTS
    }
    exceeding_count = sum(1 for length in sorted_lengths if length > threshold)
    exceeding_pct = (exceeding_count / total) * 100.0

    return {
        "count": total,
        "min_chars": sorted_lengths[0],
        "max_chars": sorted_lengths[-1],
        "mean_chars": mean_value,
        "std_dev_chars": std_dev_value,
        "percentiles": percentiles,
        "exceeding_threshold_chars": threshold,
        "exceeding_threshold_count": exceeding_count,
        "exceeding_threshold_pct": exceeding_pct,
    }


# ---------------------------------------------------------------------------
# 4. Distribution analysis and inspection helpers
# ---------------------------------------------------------------------------


def compute_length_distribution(
    lengths: Sequence[int],
    buckets: Sequence[tuple[str, int, int | None]] = LENGTH_BUCKETS,
) -> list[DistributionBucket]:
    """Bin paragraph lengths into frequency buckets with counts and percentages.

    Each bucket checks inclusive bounds ``min_chars <= length <= max_chars``
    (or ``length >= min_chars`` when ``max_chars`` is ``None``).

    Args:
        lengths: Sequence of paragraph character lengths.
        buckets: Ordered bucket definitions ``(label, min_chars, max_chars)``.

    Returns:
        List of ``DistributionBucket`` records in the same order as ``buckets``.
    """
    total = len(lengths)
    counts = [0] * len(buckets)

    for length in lengths:
        for idx, (_, min_chars, max_chars) in enumerate(buckets):
            if length >= min_chars and (max_chars is None or length <= max_chars):
                counts[idx] += 1
                break

    distribution: list[DistributionBucket] = []
    for (label, min_chars, max_chars), count in zip(buckets, counts):
        percentage = (count / total * 100.0) if total else 0.0
        distribution.append(
            {
                "label": label,
                "min_chars": min_chars,
                "max_chars": max_chars,
                "count": count,
                "percentage": percentage,
            }
        )
    return distribution


def make_text_preview(text: str, limit: int = DEFAULT_PREVIEW_LIMIT) -> str:
    """Collapse internal whitespace and truncate text to a single-line preview.

    Args:
        text: Source paragraph text.
        limit: Maximum preview length in characters (including ellipsis).

    Returns:
        Compact single-line preview string.
    """
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    if limit <= 3:
        return compact[:limit]
    return compact[: limit - 3] + "..."


def find_longest_paragraphs(
    paragraphs: Sequence[ParagraphRecord],
    *,
    top_n: int = DEFAULT_TOP_LONGEST,
    preview_limit: int = DEFAULT_PREVIEW_LIMIT,
) -> list[LongestParagraphSummary]:
    """Return the longest paragraphs ordered deterministically by length descending.

    Ties break by ``(page_number, paragraph_index)`` so output is reproducible.

    Args:
        paragraphs: Extracted paragraph records.
        top_n: Maximum number of longest paragraphs to return.
        preview_limit: Maximum character length of each text preview.

    Returns:
        List of up to ``top_n`` ``LongestParagraphSummary`` items.
    """
    if top_n <= 0 or not paragraphs:
        return []

    ranked = sorted(
        paragraphs,
        key=lambda item: (-item["char_count"], item["page_number"], item["paragraph_index"]),
    )
    return [
        {
            "document_name": item["document_name"],
            "page_number": item["page_number"],
            "paragraph_index": item["paragraph_index"],
            "char_count": item["char_count"],
            "preview": make_text_preview(item["text"], limit=preview_limit),
        }
        for item in ranked[:top_n]
    ]


def inspect_page(pages: Sequence[dict], page_number: int) -> list[PageInspection]:
    """Build paragraph-level inspection details for a specific 1-based page number.

    Args:
        pages: Sequence of validated page dictionaries.
        page_number: 1-based page number to inspect.

    Returns:
        List of ``PageInspection`` records matching ``page_number`` (empty if not found).
    """
    inspections: list[PageInspection] = []
    for page in pages:
        if page["page_number"] != page_number:
            continue
        paragraphs = extract_page_paragraphs(page)
        inspections.append(
            {
                "document_name": page["document_name"],
                "page_number": page["page_number"],
                "is_empty": len(paragraphs) == 0,
                "total_chars": len(page["text"]),
                "paragraph_count": len(paragraphs),
                "paragraphs": paragraphs,
            }
        )
    return inspections


def analyze_pages(
    pages: Iterable[dict],
    *,
    threshold: int = DEFAULT_OVER_LENGTH_THRESHOLD,
    top_n: int = DEFAULT_TOP_LONGEST,
    preview_limit: int = DEFAULT_PREVIEW_LIMIT,
) -> DocumentAnalysisReport:
    """Run full paragraph-level EDA over an iterable of page records.

    Args:
        pages: Iterable of page records (typically loaded from ``pages_cleaned.json``).
        threshold: Character length cutoff for oversized-paragraph reporting.
        top_n: Number of longest paragraphs to include in the report.
        preview_limit: Maximum character length of previews for longest paragraphs.

    Returns:
        Structured ``DocumentAnalysisReport`` ready for display or JSON export.
    """
    validated_pages = validate_page_records(pages)
    paragraphs, empty_pages = extract_paragraphs(validated_pages)
    lengths = [paragraph["char_count"] for paragraph in paragraphs]

    total_pages = len(validated_pages)
    empty_page_count = len(empty_pages)
    non_empty_pages = total_pages - empty_page_count

    return {
        "total_pages": total_pages,
        "non_empty_pages": non_empty_pages,
        "empty_page_count": empty_page_count,
        "empty_pages": empty_pages,
        "total_paragraphs": len(paragraphs),
        "statistics": calculate_length_statistics(lengths, threshold=threshold),
        "distribution": compute_length_distribution(lengths),
        "longest_paragraphs": find_longest_paragraphs(
            paragraphs,
            top_n=top_n,
            preview_limit=preview_limit,
        ),
    }


# ---------------------------------------------------------------------------
# 5. Output formatting
# ---------------------------------------------------------------------------


def _format_overview_section(report: DocumentAnalysisReport, source_label: str | None) -> list[str]:
    """Format page counts, empty-page listing, and total paragraph count."""
    lines = ["=== Document Structure EDA ==="]
    if source_label:
        lines.append(f"Source: {source_label}")
    lines.append(f"Total pages: {report['total_pages']}")
    lines.append(f"Non-empty pages: {report['non_empty_pages']}")
    lines.append(f"Empty pages: {report['empty_page_count']}")
    if report["empty_pages"]:
        page_list = ", ".join(str(num) for num in report["empty_pages"])
        lines.append(f"Empty page numbers: {page_list}")
    lines.append(f"Total paragraphs (non-empty): {report['total_paragraphs']}")
    return lines


def _format_statistics_section(stats: LengthStatistics) -> list[str]:
    """Format descriptive statistics, percentiles, and threshold exceedance."""
    lines = ["", "--- Paragraph Length Statistics (characters) ---"]
    if stats["count"] == 0:
        lines.append("No non-empty paragraphs found.")
        return lines

    percentiles = stats["percentiles"]
    threshold = stats["exceeding_threshold_chars"]
    lines.extend(
        [
            f"Min: {stats['min_chars']:,}",
            f"Max: {stats['max_chars']:,}",
            f"Average (mean): {stats['mean_chars']:,.2f}",
            f"Std dev (population): {stats['std_dev_chars']:,.2f}",
            f"P25: {percentiles['p25']:,.2f}",
            f"P50 (median): {percentiles['p50']:,.2f}",
            f"P75: {percentiles['p75']:,.2f}",
            f"P90: {percentiles['p90']:,.2f}",
            f"P95: {percentiles['p95']:,.2f}",
            f"P99: {percentiles['p99']:,.2f}",
            (
                f"Exceeding {threshold:,} chars: "
                f"{stats['exceeding_threshold_count']:,} / {stats['count']:,} "
                f"({stats['exceeding_threshold_pct']:.2f}%)"
            ),
        ]
    )
    return lines


def _format_distribution_section(distribution: Sequence[DistributionBucket]) -> list[str]:
    """Format the paragraph-length frequency table with aligned columns."""
    lines = [
        "",
        "--- Paragraph Length Distribution ---",
        f"{'Range (chars)':<14} {'Count':>8} {'Percent':>10}",
        f"{'-' * 14} {'-' * 8} {'-' * 10}",
    ]
    for bucket in distribution:
        lines.append(
            f"{bucket['label']:<14} {bucket['count']:>8,} {bucket['percentage']:>9.2f}%"
        )
    return lines


def _format_longest_section(longest: Sequence[LongestParagraphSummary]) -> list[str]:
    """Format the ranked list of longest paragraphs with page numbers and previews."""
    lines = ["", f"--- Top {len(longest) or DEFAULT_TOP_LONGEST} Longest Paragraphs ---"]
    if not longest:
        lines.append("(none)")
        return lines

    for rank, item in enumerate(longest, start=1):
        lines.append(
            f"{rank}. Page {item['page_number']} "
            f"(paragraph {item['paragraph_index']}, {item['char_count']:,} chars): "
            f"{item['preview']!r}"
        )
    return lines


def format_analysis_report(
    report: DocumentAnalysisReport,
    *,
    source_label: str | None = None,
) -> str:
    """Render a complete human-readable EDA report as a formatted string.

    Args:
        report: Analysis output produced by ``analyze_pages``.
        source_label: Optional input file path displayed in the header.

    Returns:
        Multi-line formatted text report.
    """
    sections = [
        *_format_overview_section(report, source_label),
        *_format_statistics_section(report["statistics"]),
        *_format_distribution_section(report["distribution"]),
        *_format_longest_section(report["longest_paragraphs"]),
    ]
    return "\n".join(sections)


def format_page_inspection(
    inspections: Sequence[PageInspection],
    page_number: int,
) -> str:
    """Render detailed paragraph boundaries for an inspected page.

    Args:
        inspections: Output from ``inspect_page`` for the requested page number.
        page_number: Requested 1-based page number.

    Returns:
        Multi-line formatted page inspection text.
    """
    if not inspections:
        return f"\nNo page record found for page {page_number}."

    lines: list[str] = []
    for item in inspections:
        lines.append(
            f"\n=== Page {item['page_number']} Inspection ({item['document_name']}) ==="
        )
        if item["is_empty"]:
            lines.append("Status: EMPTY (0 paragraphs, 0 characters)")
            continue
        lines.append(
            f"Paragraphs: {item['paragraph_count']} | Total page chars: {item['total_chars']:,}"
        )
        for paragraph in item["paragraphs"]:
            lines.append(
                f"\n[Paragraph {paragraph['paragraph_index']} | "
                f"{paragraph['char_count']:,} chars]"
            )
            lines.append(paragraph["text"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI orchestration
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for standalone document EDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pages_path",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to preprocessed page records JSON (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--page",
        type=int,
        help="Inspect extracted paragraphs for this 1-based page number",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to export analysis statistics as JSON",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing JSON output file when --output is set",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Orchestrate loading, analysis, optional JSON export, and console reporting."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.page is not None and args.page < 1:
        parser.error("--page must be greater than 0")

    input_path = args.pages_path.expanduser()
    try:
        pages = load_page_records(input_path)
        report = analyze_pages(pages)
        if args.output is not None:
            output_path = args.output.expanduser()
            write_json(output_path, report, source=input_path, overwrite=args.overwrite)
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if args.output is not None:
        print(f"Saved analysis report to {args.output.expanduser()}")

    print(format_analysis_report(report, source_label=str(input_path)))
    if args.page is not None:
        inspections = inspect_page(pages, args.page)
        print(format_page_inspection(inspections, args.page))


if __name__ == "__main__":
    main()
