"""Offline unit tests for standalone PDF page preprocessing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from app.chunking import chunk_pages
from app.ingestion import extract_pdf_text
from app.preprocessing import (
    clean_page_text,
    normalize_boundary_line,
    preprocess_pages,
)

SAMPLE_PDF = Path(__file__).resolve().parent / "fixtures" / "sample_manual.pdf"


def _make_page(page_number: int, text: str, *, document_name: str = "manual.pdf") -> dict:
    return {
        "document_name": document_name,
        "page_number": page_number,
        "text": text,
        "needs_inspection": not bool(text.strip()),
    }


def test_template_detection_normalizes_page_and_track_numbers_at_boundaries_only() -> None:
    pages = [
        _make_page(
            1,
            "\n".join(
                [
                    "Acme Recovery Manual",
                    "Track 1",
                    "Page 1 of 5",
                    "",
                    "Opening overview paragraph with unique body details.",
                    "",
                    "Acme Recovery Manual",
                    "",
                    "Additional closing body line.",
                    "More interior context line.",
                    "Final unique sentence on page one.",
                ]
            ),
        ),
        _make_page(
            2,
            "\n".join(
                [
                    "Acme Recovery Manual",
                    "Track 2",
                    "Page 2 of 5",
                    "",
                    "Second page body discussing daily routines.",
                    "Another detail line on page two.",
                ]
            ),
        ),
        _make_page(
            3,
            "\n".join(
                [
                    "Acme Recovery Manual",
                    "Track 3",
                    "Page 3 of 5",
                    "",
                    "Third page body covering safety checklists.",
                    "Another detail line on page three.",
                ]
            ),
        ),
        _make_page(
            4,
            "\n".join(
                [
                    "Acme Recovery Manual",
                    "Track 4",
                    "Page 4 of 5",
                    "",
                    "Fourth page body describing equipment maintenance.",
                ]
            ),
        ),
        _make_page(
            5,
            "\n".join(
                [
                    "Special Cover Notice",
                    "Fifth page without the standard header.",
                    "Page 5 of 5",
                ]
            ),
        ),
    ]
    snapshot = copy.deepcopy(pages)

    result = preprocess_pages(pages, template_threshold=0.60)

    # Original input records must remain completely unchanged.
    assert pages == snapshot

    detected = {item["pattern"]: item for item in result.templates}
    assert "Acme Recovery Manual" in detected
    assert detected["Acme Recovery Manual"]["page_count"] == 4
    assert "Track <TRACK>" in detected
    assert detected["Track <TRACK>"]["page_count"] == 4
    assert "Page <PAGE> of <TOTAL>" in detected
    assert detected["Page <PAGE> of <TOTAL>"]["page_count"] == 5

    # Boundary occurrences are removed, while the interior occurrence on page 1 stays.
    page1_lines = result.pages[0]["text"].splitlines()
    assert page1_lines[0] == "Opening overview paragraph with unique body details."
    assert "Acme Recovery Manual" in page1_lines
    assert "Track 1" not in result.pages[0]["text"]
    assert "Page 1 of 5" not in result.pages[0]["text"]
    assert "Page 5 of 5" not in result.pages[4]["text"]
    assert "Special Cover Notice" in result.pages[4]["text"]


def test_template_detection_handles_stacked_four_line_header_and_threshold() -> None:
    # Mirrors PyMuPDF extracting a 3-line header followed by Page X of Y on line 4.
    pages = [
        _make_page(
            idx,
            "\n".join(
                [
                    "Triangle Area SAA",
                    "Recovery Manual Steps 1 - 9",
                    f"Track {idx}",
                    f"Page {idx} of 4",
                    "",
                    "Section Subheader" if idx <= 2 else f"Unique heading {idx}",
                    "",
                    f"Body paragraph number {idx} with meaningful content.",
                ]
            ),
        )
        for idx in range(1, 5)
    ]

    # Default 60% threshold removes the 4 recurring header/page lines, keeps 50% subheader.
    default_result = preprocess_pages(pages, template_threshold=0.60)
    patterns = {item["pattern"] for item in default_result.templates}
    assert patterns == {
        "Triangle Area SAA",
        "Recovery Manual Steps 1 - 9",
        "Track <TRACK>",
        "Page <PAGE> of <TOTAL>",
    }
    assert "Section Subheader" in default_result.pages[0]["text"]
    assert all(f"Page {i} of 4" not in p["text"] for i, p in enumerate(default_result.pages, 1))

    # Lowering threshold to 50% also removes the 2/4 (50%) subheader.
    lower_result = preprocess_pages(pages, template_threshold=0.50)
    lower_patterns = {item["pattern"] for item in lower_result.templates}
    assert "Section Subheader" in lower_patterns
    assert "Section Subheader" not in lower_result.pages[0]["text"]


def test_meaningful_chapter_headings_and_section_numbers_are_preserved() -> None:
    # Verify boundary normalization leaves meaningful headings untouched.
    assert normalize_boundary_line("Chapter 1") == "Chapter 1"
    assert normalize_boundary_line("Section 2: Field Water Filtration") == (
        "Section 2: Field Water Filtration"
    )
    assert normalize_boundary_line("Step 4") == "Step 4"
    assert normalize_boundary_line("1.2 Safety Procedures") == "1.2 Safety Procedures"
    assert normalize_boundary_line("Page 12 of 181") == "Page <PAGE> of <TOTAL>"
    assert normalize_boundary_line("Track 3") == "Track <TRACK>"
    assert normalize_boundary_line("42") == "<PAGE>"
    assert normalize_boundary_line("- 7 -") == "- <PAGE> -"

    pages = [
        _make_page(
            idx,
            "\n".join(
                [
                    f"Chapter {idx}",
                    f"Section {idx}.1: Operational Guidelines",
                    f"Step {idx}",
                    "",
                    f"Boil water for {idx} minutes at 2,000 meters elevation.",
                    f"{idx}",
                ]
            ),
        )
        for idx in range(1, 5)
    ]

    result = preprocess_pages(pages)
    patterns = {item["pattern"] for item in result.templates}
    assert patterns == {"<PAGE>"}

    for idx, page in enumerate(result.pages, start=1):
        assert f"Chapter {idx}" in page["text"]
        assert f"Section {idx}.1: Operational Guidelines" in page["text"]
        assert f"Step {idx}" in page["text"]
        assert f"Boil water for {idx} minutes at 2,000 meters elevation." in page["text"]
        assert page["text"].splitlines()[-1] != str(idx)


def test_single_page_document_does_not_strip_boundary_lines() -> None:
    pages = [_make_page(1, "Title Line\nPage 1 of 1\nBody paragraph text.")]
    result = preprocess_pages(pages)
    assert result.templates == []
    assert "Title Line" in result.pages[0]["text"]
    assert "Body paragraph text." in result.pages[0]["text"]


def test_whitespace_and_worksheet_blank_cleanup_preserves_paragraphs_and_punctuation() -> None:
    raw = (
        "  “Prepare once,   check twice” —   use this log.\r\n"
        "\r\n"
        "\r\n"
        "Camp Location: ________________________________________   \r\n"
        "Your TRIGGER _______________.\r\n"
        "Keep snake_case and __init__ intact...\r\n"
        "\t  \n"
        "________________________________________________________________________\n"
        "________________________________________________________________________\n"
        "\n\n\n"
        "Notes:\n"
        "•  Verify   headlamp spares & first-aid seals!\n"
        "•  Pack out all trash — leave no trace?\n"
    )

    cleaned = clean_page_text(raw)

    assert "___" not in cleaned
    assert "“Prepare once, check twice” — use this log." in cleaned
    assert "Camp Location:" in cleaned
    assert "Your TRIGGER." in cleaned
    assert "Keep snake_case and __init__ intact..." in cleaned
    assert "• Verify headlamp spares & first-aid seals!" in cleaned
    assert "• Pack out all trash — leave no trace?" in cleaned
    # Paragraph boundaries preserved, excessive blank lines collapsed.
    assert "\n\n\n" not in cleaned
    assert "\n\n" in cleaned


def test_exact_and_near_duplicate_paragraphs_and_source_page_traceability() -> None:
    exact_para_v1 = (
        "If you have not committed this step to memory,\n"
        "stop now and memorize it before continuing."
    )
    # Same normalized text with different wrapping, spacing, and casing.
    exact_para_v2 = (
        "If you have not committed this step to memory,   "
        "STOP NOW AND MEMORIZE IT before continuing."
    )
    near_dup_base = (
        "Find someone at the Retreat to help you memorize it. "
        "This should take all of five minutes."
    )
    near_dup_variant = (
        "Find someone in the Retreat to help you memorize it. "
        "This should take all of five minutes."
    )

    pages = [
        _make_page(
            1,
            "\n".join(
                [
                    "Solar Power Basics",
                    "Folding panels charge portable batteries reliably.",
                    "Angle panels toward the afternoon sun.",
                    "",
                    exact_para_v1,
                    "",
                    near_dup_base,
                    "",
                    "Inspect wiring harnesses before departure.",
                    "Check voltage regulators for loose leads.",
                    "Store spare fuses in a dry pouch.",
                ]
            ),
        ),
        _make_page(
            2,
            "\n".join(
                [
                    "Mountain Water Safety",
                    "Alpine streams can carry unseen protozoa.",
                    "Always carry a backup filtration method.",
                    "",
                    exact_para_v2,
                    "",
                    near_dup_variant,
                    "",
                    "Boil cloudy runoff after pre-filtering sediment.",
                    "Let sanitized bottles cool before drinking.",
                    "Keep clean spouts away from untreated water.",
                ]
            ),
        ),
        _make_page(
            3,
            "\n".join(
                [
                    "Camp Shelter Planning",
                    "Pick flat drainage above meadow basins.",
                    "Stake guylines firmly against valley gusts.",
                    "",
                    exact_para_v1,
                    "",
                    "Vent rainflies overnight to reduce condensation.",
                    "Dry fabric completely before long-term storage.",
                    "Patch small mesh tears immediately in camp.",
                ]
            ),
        ),
    ]

    result = preprocess_pages(pages, near_duplicate_threshold=0.85)

    assert result.exact_duplicate_groups == 1
    assert result.exact_duplicates_removed == 2
    assert result.near_duplicate_flags == 1

    # Page 1 keeps the canonical exact paragraph and retains references to pages [1, 2, 3].
    p1, p2, p3 = result.pages
    assert "stop now and memorize it" in p1["text"]
    assert p1["source_pages"] == [1, 2, 3]
    assert len(p1["exact_duplicates"]) == 1
    assert p1["exact_duplicates"][0]["canonical_page"] == 1
    assert p1["exact_duplicates"][0]["source_pages"] == [1, 2, 3]
    assert p1["exact_duplicates"][0]["occurrence_count"] == 3

    # Pages 2 and 3 have the exact duplicate removed and retain traceability back to page 1.
    assert "memorize it before continuing" not in p2["text"].lower()
    assert "memorize it before continuing" not in p3["text"].lower()
    assert len(p2["removed_exact_duplicates"]) == 1
    assert p2["removed_exact_duplicates"][0]["canonical_page"] == 1
    assert p2["removed_exact_duplicates"][0]["source_pages"] == [1, 2, 3]
    assert len(p3["removed_exact_duplicates"]) == 1
    assert p3["removed_exact_duplicates"][0]["source_pages"] == [1, 2, 3]

    # Near-duplicate on page 2 is flagged AND kept completely unchanged for manual evaluation.
    assert near_dup_variant in p2["text"]
    assert len(p2["near_duplicates"]) == 1
    flag = p2["near_duplicates"][0]
    assert flag["matched_page"] == 1
    assert 0.85 <= flag["similarity"] < 1.0


def test_blank_pages_and_header_only_pages_preserved_with_original_numbers() -> None:
    pages = [
        _make_page(1, "Common Header\nPage 1 of 4\n\nFirst page real content."),
        _make_page(2, ""),  # Already blank
        _make_page(3, "Common Header\nPage 3 of 4\n   \n"),  # Header-only -> becomes empty
        _make_page(4, "Common Header\nPage 4 of 4\n\nFourth page real content."),
    ]

    result = preprocess_pages(pages)

    assert [p["page_number"] for p in result.pages] == [1, 2, 3, 4]
    assert result.pages[1]["text"] == ""
    assert result.pages[1]["needs_inspection"] is True
    assert result.pages[2]["text"] == ""
    assert result.pages[2]["needs_inspection"] is True
    assert result.pages[0]["needs_inspection"] is False
    assert result.pages[3]["needs_inspection"] is False
    assert result.blank_pages == [2, 3]


def test_sample_manual_fixture_preprocesses_and_feeds_chunking() -> None:
    pages = extract_pdf_text(SAMPLE_PDF)
    result = preprocess_pages(pages)

    assert [p["page_number"] for p in result.pages] == [1, 2, 3, 4, 5]
    assert result.pages[1]["needs_inspection"] is True
    assert result.pages[1]["text"] == ""
    # Worksheet underscores on page 5 are removed while Unicode punctuation is preserved.
    page5_text = result.pages[4]["text"]
    assert "____" not in page5_text
    assert "“Prepare once, check twice”" in page5_text
    assert "—" in page5_text
    assert "Camp Location:" in page5_text

    # Preprocessed records feed directly into existing chunk_pages without modification.
    chunks = chunk_pages(result.pages, chunk_size=800, overlap=150)
    assert len(chunks) > 0
    assert [c for c in chunks if c["page_number"] == 2] == []


def test_cli_runs_independently_supports_page_inspection_and_overwrite(tmp_path: Path) -> None:
    input_path = tmp_path / "pages.json"
    output_path = tmp_path / "pages_cleaned.json"
    records = [
        _make_page(
            1,
            "Manual Header\nPage 1 of 5\n\nChapter 1: Setup\n\n"
            "First page body paragraph with details.\n\nNotes: _______",
        ),
        _make_page(
            2,
            "Manual Header\nPage 2 of 5\n\nChapter 2: Usage\n\n"
            "First page body paragraph with details.\n\nSecond unique paragraph.",
        ),
        _make_page(
            3,
            "Manual Header\nPage 3 of 5\n\nChapter 3: Review\n\n"
            "Third page unique discussion paragraph.\n\nExtra closing notes.",
        ),
        _make_page(
            4,
            "Manual Header\nPage 4 of 5\n\nChapter 4: Appendix\n\n"
            "Fourth page reference checklist and glossary.",
        ),
        _make_page(5, ""),
    ]
    raw_json = json.dumps(records, indent=2) + "\n"
    input_path.write_text(raw_json, encoding="utf-8")

    # 1. Refuses writing to the same path as input.
    same_file = subprocess.run(
        [sys.executable, "-m", "app.preprocessing", str(input_path), "--output", str(input_path), "--overwrite"],
        capture_output=True,
        text=True,
    )
    assert same_file.returncode != 0
    assert "different files" in same_file.stderr

    # 2. Succeeds writing to a separate output file with --page inspection.
    first_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.preprocessing",
            str(input_path),
            "--output",
            str(output_path),
            "--page",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert first_run.returncode == 0, first_run.stderr
    assert "Detected header/footer templates" in first_run.stdout
    assert "Characters removed:" in first_run.stdout
    assert "Exact duplicate paragraphs:" in first_run.stdout
    assert "Near-duplicate paragraphs flagged:" in first_run.stdout
    assert "=== Page 1 Inspection" in first_run.stdout
    assert "--- BEFORE (original) ---" in first_run.stdout
    assert "--- AFTER (preprocessed) ---" in first_run.stdout

    # Input JSON must be byte-for-byte unchanged.
    assert input_path.read_text(encoding="utf-8") == raw_json

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(saved) == 5
    assert saved[0]["source_pages"] == [1, 2]
    assert saved[4]["needs_inspection"] is True

    # 3. Refuses to overwrite without --overwrite.
    no_overwrite = subprocess.run(
        [sys.executable, "-m", "app.preprocessing", str(input_path), "--output", str(output_path)],
        capture_output=True,
        text=True,
    )
    assert no_overwrite.returncode != 0
    assert "--overwrite" in no_overwrite.stderr

    # 4. Succeeds with --overwrite.
    with_overwrite = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.preprocessing",
            str(input_path),
            "--output",
            str(output_path),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
    )
    assert with_overwrite.returncode == 0, with_overwrite.stderr


@pytest.mark.parametrize(
    "kwargs",
    [
        {"boundary_lines": 0},
        {"template_threshold": 0.0},
        {"template_threshold": 1.5},
        {"near_duplicate_threshold": 0.0},
        {"near_duplicate_threshold": 1.0},
        {"min_paragraph_chars": 0},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        preprocess_pages([_make_page(1, "Hello")], **kwargs)
