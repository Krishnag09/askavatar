"""Offline unit tests for standalone document structure EDA."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from app.document_analysis import (
    analyze_pages,
    calculate_length_statistics,
    compute_length_distribution,
    compute_percentile,
    extract_paragraphs,
    find_longest_paragraphs,
    format_analysis_report,
    format_page_inspection,
    inspect_page,
    make_text_preview,
    validate_page_records,
)


def _make_page(page_number: int, text: str, *, document_name: str = "manual.pdf") -> dict:
    return {
        "document_name": document_name,
        "page_number": page_number,
        "text": text,
        "needs_inspection": not bool(text.strip()),
        "source_pages": [page_number],
        "exact_duplicates": [],
        "removed_exact_duplicates": [],
        "near_duplicates": [],
    }


def test_paragraph_extraction_respects_boundaries_and_reports_empty_pages() -> None:
    pages = [
        _make_page(
            1,
            "Heading One\n\nFirst paragraph line 1\nline 2.\n   \n\n\nSecond paragraph.",
        ),
        _make_page(2, ""),
        _make_page(3, "   \n\t\n  "),
        _make_page(4, "Windows line endings\r\n\r\nStill split cleanly."),
    ]

    paragraphs, empty_pages = extract_paragraphs(pages)

    assert empty_pages == [2, 3]
    assert len(paragraphs) == 5
    assert [p["page_number"] for p in paragraphs] == [1, 1, 1, 4, 4]
    assert [p["paragraph_index"] for p in paragraphs] == [1, 2, 3, 1, 2]
    assert paragraphs[0]["text"] == "Heading One"
    assert paragraphs[1]["text"] == "First paragraph line 1\nline 2."
    assert paragraphs[1]["char_count"] == len("First paragraph line 1\nline 2.")
    assert paragraphs[2]["text"] == "Second paragraph."
    assert paragraphs[3]["text"] == "Windows line endings"
    assert paragraphs[4]["text"] == "Still split cleanly."


def test_compute_percentile_linear_interpolation_and_edge_cases() -> None:
    assert compute_percentile([], 50.0) == 0.0
    assert compute_percentile([42], 25.0) == 42.0
    assert compute_percentile([42], 99.0) == 42.0

    # For 5 sorted values [10, 20, 30, 40, 50], ranks for P0/P25/P50/P75/P100 are exact integers.
    five_values = [10, 20, 30, 40, 50]
    assert compute_percentile(five_values, 0.0) == 10.0
    assert compute_percentile(five_values, 25.0) == 20.0
    assert compute_percentile(five_values, 50.0) == 30.0
    assert compute_percentile(five_values, 75.0) == 40.0
    assert compute_percentile(five_values, 100.0) == 50.0

    # Fractional rank checks on [10, 20, 30, 40]:
    # rank = (p/100) * 3 -> P25: 0.75 (17.5), P50: 1.5 (25.0), P90: 2.7 (37.0), P95: 2.85 (38.5), P99: 2.97 (39.7)
    four_values = [10, 20, 30, 40]
    assert compute_percentile(four_values, 25.0) == pytest.approx(17.5)
    assert compute_percentile(four_values, 50.0) == pytest.approx(25.0)
    assert compute_percentile(four_values, 75.0) == pytest.approx(32.5)
    assert compute_percentile(four_values, 90.0) == pytest.approx(37.0)
    assert compute_percentile(four_values, 95.0) == pytest.approx(38.5)
    assert compute_percentile(four_values, 99.0) == pytest.approx(39.7)

    with pytest.raises(ValueError):
        compute_percentile(four_values, -1.0)
    with pytest.raises(ValueError):
        compute_percentile(four_values, 100.1)


def test_calculate_length_statistics_and_800_char_threshold() -> None:
    # 800 does NOT exceed 800; 801 DOES exceed 800.
    lengths = [100, 200, 800, 801]
    stats = calculate_length_statistics(lengths, threshold=800)

    expected_mean = sum(lengths) / len(lengths)
    expected_pstdev = math.sqrt(sum((x - expected_mean) ** 2 for x in lengths) / len(lengths))

    assert stats["count"] == 4
    assert stats["min_chars"] == 100
    assert stats["max_chars"] == 801
    assert stats["mean_chars"] == pytest.approx(expected_mean)
    assert stats["std_dev_chars"] == pytest.approx(expected_pstdev)
    assert stats["percentiles"]["p50"] == pytest.approx(500.0)
    assert stats["exceeding_threshold_chars"] == 800
    assert stats["exceeding_threshold_count"] == 1
    assert stats["exceeding_threshold_pct"] == pytest.approx(25.0)

    # Single-observation corpus has zero standard deviation rather than raising StatisticsError.
    single_stats = calculate_length_statistics([500])
    assert single_stats["std_dev_chars"] == 0.0
    assert single_stats["percentiles"]["p99"] == 500.0


def test_distribution_exact_bucket_boundaries() -> None:
    # Include both endpoints of every bounded range plus the start of the open-ended tail.
    boundary_lengths = [
        1,
        200,      # 1-200 -> 2
        201,
        400,      # 201-400 -> 2
        401,
        600,      # 401-600 -> 2
        601,
        800,      # 601-800 -> 2
        801,
        1200,     # 801-1200 -> 2
        1201,
        2000,     # 1201-2000 -> 2
        2001,
        3500,     # Above 2000 -> 2
    ]

    distribution = compute_length_distribution(boundary_lengths)

    assert [bucket["label"] for bucket in distribution] == [
        "1-200",
        "201-400",
        "401-600",
        "601-800",
        "801-1200",
        "1201-2000",
        "Above 2000",
    ]
    assert [bucket["count"] for bucket in distribution] == [2, 2, 2, 2, 2, 2, 2]
    assert sum(bucket["percentage"] for bucket in distribution) == pytest.approx(100.0)
    for bucket in distribution:
        assert bucket["percentage"] == pytest.approx(2 / 14 * 100.0)


def test_empty_inputs_are_handled_gracefully() -> None:
    empty_list_report = analyze_pages([])
    assert empty_list_report["total_pages"] == 0
    assert empty_list_report["non_empty_pages"] == 0
    assert empty_list_report["empty_page_count"] == 0
    assert empty_list_report["empty_pages"] == []
    assert empty_list_report["total_paragraphs"] == 0
    assert empty_list_report["statistics"]["count"] == 0
    assert empty_list_report["statistics"]["mean_chars"] == 0.0
    assert empty_list_report["statistics"]["percentiles"]["p50"] == 0.0
    assert all(bucket["count"] == 0 and bucket["percentage"] == 0.0 for bucket in empty_list_report["distribution"])
    assert empty_list_report["longest_paragraphs"] == []
    assert "No non-empty paragraphs found." in format_analysis_report(empty_list_report)

    all_blank_report = analyze_pages([_make_page(1, ""), _make_page(2, "   \n\n  ")])
    assert all_blank_report["total_pages"] == 2
    assert all_blank_report["non_empty_pages"] == 0
    assert all_blank_report["empty_page_count"] == 2
    assert all_blank_report["empty_pages"] == [1, 2]
    assert all_blank_report["total_paragraphs"] == 0
    assert all_blank_report["statistics"]["exceeding_threshold_pct"] == 0.0


def test_longest_paragraphs_ranking_tie_breaking_and_preview() -> None:
    pages = [
        _make_page(1, "a" * 50 + "\n\n" + "b" * 300),
        _make_page(2, "c" * 300 + "\n\n" + "d" * 100),
        _make_page(3, "e" * 500 + "\n\n" + "f" * 200 + "\n\n" + "g" * 10),
    ]
    paragraphs, _ = extract_paragraphs(pages)

    top_five = find_longest_paragraphs(paragraphs, top_n=5, preview_limit=20)

    assert len(top_five) == 5
    # Deterministic order: 500 (p3), 300 (p1 before p2), 200 (p3), 100 (p2).
    assert [(item["page_number"], item["char_count"]) for item in top_five] == [
        (3, 500),
        (1, 300),
        (2, 300),
        (3, 200),
        (2, 100),
    ]
    assert len(top_five[0]["preview"]) == 20
    assert top_five[0]["preview"].endswith("...")
    assert make_text_preview("line 1\n   line 2", limit=50) == "line 1 line 2"


def test_page_inspection_covers_populated_empty_and_missing_pages() -> None:
    pages = [
        _make_page(1, "Intro heading\n\nFirst body paragraph."),
        _make_page(2, "   "),
    ]

    page1 = inspect_page(pages, 1)
    assert len(page1) == 1
    assert page1[0]["is_empty"] is False
    assert page1[0]["paragraph_count"] == 2
    rendered_page1 = format_page_inspection(page1, 1)
    assert "Page 1 Inspection" in rendered_page1
    assert "[Paragraph 1 | 13 chars]" in rendered_page1
    assert "First body paragraph." in rendered_page1

    page2 = inspect_page(pages, 2)
    assert page2[0]["is_empty"] is True
    assert "EMPTY" in format_page_inspection(page2, 2)

    missing = inspect_page(pages, 99)
    assert missing == []
    assert "No page record found for page 99." in format_page_inspection(missing, 99)


def test_validate_page_records_rejects_malformed_and_duplicate_records() -> None:
    with pytest.raises(ValueError):
        validate_page_records([{"document_name": "doc.pdf", "page_number": True, "text": "x"}])
    with pytest.raises(ValueError):
        validate_page_records([_make_page(1, "a"), _make_page(1, "b")])


def test_cli_runs_report_page_inspection_and_json_export(tmp_path: Path) -> None:
    input_path = tmp_path / "pages_cleaned.json"
    output_path = tmp_path / "eda_report.json"
    pages = [
        _make_page(1, "Short title\n\n" + ("word " * 180).strip()),
        _make_page(2, ""),
        _make_page(3, "Page three paragraph one.\n\nPage three paragraph two."),
    ]
    input_path.write_text(json.dumps(pages, indent=2) + "\n", encoding="utf-8")

    # 1. Standard report + page inspection + JSON export.
    run_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.document_analysis",
            str(input_path),
            "--page",
            "3",
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    assert run_ok.returncode == 0, run_ok.stderr
    assert "=== Document Structure EDA ===" in run_ok.stdout
    assert "Empty pages: 1" in run_ok.stdout
    assert "Empty page numbers: 2" in run_ok.stdout
    assert "P50 (median):" in run_ok.stdout
    assert "Exceeding 800 chars: 1 / 4 (25.00%)" in run_ok.stdout
    assert "=== Page 3 Inspection" in run_ok.stdout
    assert "Page three paragraph two." in run_ok.stdout

    exported = json.loads(output_path.read_text(encoding="utf-8"))
    assert exported["total_pages"] == 3
    assert exported["non_empty_pages"] == 2
    assert exported["empty_pages"] == [2]
    assert exported["total_paragraphs"] == 4
    assert exported["statistics"]["exceeding_threshold_count"] == 1
    assert len(exported["distribution"]) == 7

    # 2. Refuses overwriting existing output without --overwrite.
    no_overwrite = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.document_analysis",
            str(input_path),
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    assert no_overwrite.returncode != 0
    assert "--overwrite" in no_overwrite.stderr

    # 3. Succeeds with --overwrite.
    with_overwrite = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.document_analysis",
            str(input_path),
            "--output",
            str(output_path),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
    )
    assert with_overwrite.returncode == 0, with_overwrite.stderr

    # 4. Refuses writing over the input file itself.
    same_file = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.document_analysis",
            str(input_path),
            "--output",
            str(input_path),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
    )
    assert same_file.returncode != 0
    assert "different files" in same_file.stderr
