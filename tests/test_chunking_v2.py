"""Offline unit tests for V2 structure-aware recursive chunking."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from app.chunking import (
    STRATEGY_RECURSIVE,
    VERSION_V2,
    chunk_pages,
    chunk_pages_recursive,
    chunk_pages_recursive_with_stats,
    compute_chunking_metrics,
    is_heading,
    split_oversized_paragraph,
)
from app.embeddings import load_chunks
from app.indexing import build_chunk_metadata
from app.preprocessing import hash_paragraph, preprocess_pages


def _make_page(
    page_number: int,
    text: str,
    *,
    document_name: str = "manual.pdf",
    source_pages: list[int] | None = None,
    exact_duplicates: list[dict] | None = None,
) -> dict:
    return {
        "document_name": document_name,
        "page_number": page_number,
        "text": text,
        "needs_inspection": not bool(text.strip()),
        "source_pages": source_pages if source_pages is not None else [page_number],
        "exact_duplicates": exact_duplicates if exact_duplicates is not None else [],
        "removed_exact_duplicates": [],
        "near_duplicates": [],
    }


def _assert_no_loss_or_duplication(pages: list[dict], chunks: list[dict]) -> None:
    """Assert every non-whitespace character on every page appears once in exact order."""
    by_page: dict[tuple[str, int], list[dict]] = {}
    for chunk in chunks:
        key = (chunk["document_name"], chunk["page_number"])
        by_page.setdefault(key, []).append(chunk)

    for page in pages:
        key = (page["document_name"], page["page_number"])
        expected = "".join(page["text"].split())
        actual = "".join("".join(c["text"].split()) for c in by_page.get(key, []))
        assert actual == expected, f"Content mismatch on {key}"


def test_paragraph_packing_and_page_boundaries() -> None:
    pages = [
        _make_page(1, "Alpha paragraph one.\n\nBeta paragraph two.\n\nGamma paragraph three."),
        _make_page(2, "Delta on page two."),
    ]

    # Budget 45 fits Alpha (20) + "\n\n" (2) + Beta (19) = 41, but not Gamma (22).
    chunks = chunk_pages_recursive(pages, chunk_size=45, overlap=0)

    assert len(chunks) == 3
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["text"] == "Alpha paragraph one.\n\nBeta paragraph two."
    assert chunks[0]["paragraph_ids"] == ["p1_para1", "p1_para2"]
    assert chunks[0]["split_fallback"] is None
    assert chunks[0]["strategy"] == STRATEGY_RECURSIVE
    assert chunks[0]["strategy_version"] == VERSION_V2

    assert chunks[1]["page_number"] == 1
    assert chunks[1]["text"] == "Gamma paragraph three."
    assert chunks[1]["paragraph_ids"] == ["p1_para3"]

    # Page 2 never merges into page 1 even though Gamma + Delta would fit in 45 chars.
    assert chunks[2]["page_number"] == 2
    assert chunks[2]["text"] == "Delta on page two."
    assert chunks[2]["paragraph_ids"] == ["p2_para1"]

    assert all(len(c["text"]) <= 45 for c in chunks)
    _assert_no_loss_or_duplication(pages, chunks)


def test_oversized_bulleted_list_splits_between_items_not_mid_wrap() -> None:
    # Each bullet item wraps across two lines; ordinary wraps inside items must stay intact.
    list_paragraph = "\n".join(
        [
            "▪ First recovery guideline explains how to build a steady daily routine",
            "across mornings and evenings without burning out.",
            "▪ Second recovery guideline describes calling a trusted sponsor whenever",
            "stressful triggers appear unexpectedly at work.",
            "▪ Third recovery guideline recommends keeping a brief reflection journal",
            "to notice recurring emotional patterns early.",
        ]
    )
    pages = [_make_page(1, list_paragraph)]

    chunks, oversized = chunk_pages_recursive_with_stats(pages, chunk_size=260, overlap=0)

    assert oversized == 1
    assert len(chunks) == 2
    assert all(c["split_fallback"] == "line" for c in chunks)
    assert all(len(c["text"]) <= 260 for c in chunks)
    # First chunk holds two complete wrapped bullet items; second starts at the third bullet.
    assert chunks[0]["text"].startswith("▪ First recovery guideline")
    assert chunks[0]["text"].endswith("unexpectedly at work.")
    assert chunks[1]["text"].startswith("▪ Third recovery guideline")
    _assert_no_loss_or_duplication(pages, chunks)


def test_oversized_table_splits_on_line_boundaries() -> None:
    rows = [f"Item {idx:02d}  Code-{idx:02d}" for idx in range(1, 21)]
    table_text = "\n".join(rows)
    pages = [_make_page(1, table_text)]

    chunks, oversized = chunk_pages_recursive_with_stats(pages, chunk_size=120, overlap=0)

    assert oversized == 1
    assert len(chunks) >= 3
    assert all(c["split_fallback"] == "line" for c in chunks)
    assert all(len(c["text"]) <= 120 for c in chunks)
    # Every chunk begins and ends on complete table rows.
    for chunk in chunks:
        for line in chunk["text"].splitlines():
            assert line in rows
    _assert_no_loss_or_duplication(pages, chunks)


def test_oversized_prose_ignores_pdf_line_wrapping_and_splits_on_sentences() -> None:
    # Wide lines (~75 chars) wrapped mid-sentence like PyMuPDF output; abbreviations preserved.
    prose = "\n".join(
        [
            "Dr. Smith explained that recovery depends on daily honesty and steady support",
            "from peers who understand the exact challenges of compulsive behavior.",
            "Building new habits (e.g. journaling, calls, and reflection) takes patience",
            "over many weeks of consistent practice without seeking shortcuts.",
            "When setbacks happen, honest reflection turns mistakes into durable wisdom",
            "that strengthens long-term resilience for everyone involved.",
        ]
    )
    pages = [_make_page(1, prose)]

    chunks, oversized = chunk_pages_recursive_with_stats(pages, chunk_size=260, overlap=0)

    assert oversized == 1
    assert len(chunks) == 3
    assert all(c["split_fallback"] == "sentence" for c in chunks)
    assert all(len(c["text"]) <= 260 for c in chunks)
    # Sentences stay complete (no split after "Dr." or "e.g." and no split on mid-sentence wraps).
    assert chunks[0]["text"].startswith("Dr. Smith explained")
    assert chunks[0]["text"].endswith("compulsive behavior.")
    assert "e.g. journaling" in chunks[1]["text"]
    assert chunks[1]["text"].endswith("seeking shortcuts.")
    assert chunks[2]["text"].startswith("When setbacks happen,")
    _assert_no_loss_or_duplication(pages, chunks)


def test_word_and_character_fallback_boundaries() -> None:
    # Single sentence with no sentence breaks -> word fallback, never slicing inside words.
    long_sentence = " ".join(f"word{idx:02d}" for idx in range(1, 35))
    word_pieces = split_oversized_paragraph(long_sentence, max_chunk_size=60)
    assert len(word_pieces) >= 4
    assert all(p.fallback == "word" for p in word_pieces)
    assert all(len(p.text) <= 60 for p in word_pieces)
    reconstructed_words = " ".join(p.text for p in word_pieces).split()
    assert reconstructed_words == long_sentence.split()

    # Single unbroken token -> character fallback as last resort.
    unbroken = "X" * 235
    char_pieces = split_oversized_paragraph(unbroken, max_chunk_size=100)
    assert [len(p.text) for p in char_pieces] == [100, 100, 35]
    assert all(p.fallback == "char" for p in char_pieces)
    assert "".join(p.text for p in char_pieces) == unbroken


def test_heading_preservation_for_normal_and_oversized_body() -> None:
    assert is_heading("Introduction to Step 1") is True
    assert is_heading("Students Will Be Able To:") is True
    assert is_heading("What Is Step 1 Asking?") is True
    assert is_heading("This is a regular short sentence.") is False
    assert is_heading("▪ Bullet item") is False

    # Case 1: Heading would otherwise fit alone at the tail of Chunk 1 and get orphaned.
    body_one = "First section body explaining the initial recovery concept in full detail."
    heading_two = "Section 2: Daily Practice"
    body_two = "Second section body describing specific daily habits and accountability steps."
    pages = [_make_page(1, f"{body_one}\n\n{heading_two}\n\n{body_two}")]

    # Budget 115 fits body_one (74) + "\n\n" + heading_two (25) = 101, but NOT + body_two (78).
    # Heading preservation must flush body_one so heading_two starts Chunk 2 with body_two.
    chunks = chunk_pages_recursive(pages, chunk_size=115, overlap=0)

    assert len(chunks) == 2
    assert chunks[0]["text"] == body_one
    assert chunks[1]["text"] == f"{heading_two}\n\n{body_two}"
    assert chunks[1]["paragraph_ids"] == ["p1_para2", "p1_para3"]
    assert all(len(c["text"]) <= 115 for c in chunks)

    # Case 2: Heading immediately preceding an oversized paragraph stays attached to piece 1.
    long_body = (
        "Sentence one explains the core principle clearly for new readers. "
        "Sentence two adds practical guidance for everyday situations. "
        "Sentence three closes with a reminder to review progress weekly."
    )
    pages_oversized = [_make_page(1, f"{heading_two}\n\n{long_body}")]
    chunks_oversized = chunk_pages_recursive(pages_oversized, chunk_size=140, overlap=0)

    assert len(chunks_oversized) >= 2
    assert chunks_oversized[0]["text"].startswith(f"{heading_two}\n\nSentence one")
    assert chunks_oversized[0]["paragraph_ids"] == ["p1_para1", "p1_para2"]
    assert all(len(c["text"]) <= 140 for c in chunks_oversized)
    _assert_no_loss_or_duplication(pages_oversized, chunks_oversized)


def test_empty_pages_and_empty_input() -> None:
    assert chunk_pages_recursive([], chunk_size=800, overlap=0) == []
    empty_metrics = compute_chunking_metrics([])
    assert empty_metrics.total_chunks == 0
    assert empty_metrics.max_chars == 0

    pages = [
        _make_page(1, "Page one content."),
        _make_page(2, ""),
        _make_page(3, "   \n\n\t "),
        _make_page(4, "Page four content."),
    ]
    chunks = chunk_pages_recursive(pages, chunk_size=800, overlap=0)

    assert [c["page_number"] for c in chunks] == [1, 4]
    # Neighbor pointers link across skipped empty pages within the same document.
    assert chunks[0]["prev_chunk_id"] is None
    assert chunks[0]["next_chunk_id"] == chunks[1]["chunk_id"]
    assert chunks[1]["prev_chunk_id"] == chunks[0]["chunk_id"]
    assert chunks[1]["next_chunk_id"] is None


def test_deterministic_ids_and_document_boundary_links() -> None:
    pages = [
        _make_page(1, "Doc A first paragraph.\n\nDoc A second paragraph.", document_name="a.pdf"),
        _make_page(1, "Doc B first paragraph.", document_name="b.pdf"),
    ]

    first = chunk_pages_recursive(pages, chunk_size=30, overlap=0)
    second = chunk_pages_recursive(pages, chunk_size=30, overlap=0)
    assert first == second

    # Document A chunks link to each other, never across into Document B.
    assert first[0]["next_chunk_id"] == first[1]["chunk_id"]
    assert first[1]["prev_chunk_id"] == first[0]["chunk_id"]
    assert first[1]["next_chunk_id"] is None
    assert first[2]["prev_chunk_id"] is None
    assert first[2]["next_chunk_id"] is None

    # V2 IDs never collide with V1 IDs even when text and offsets match.
    v1_chunks = chunk_pages([_make_page(1, "Identical text.")], chunk_size=800, overlap=150)
    v2_chunks = chunk_pages_recursive([_make_page(1, "Identical text.")], chunk_size=800, overlap=0)
    assert v1_chunks[0]["chunk_id"] != v2_chunks[0]["chunk_id"]


def test_paragraph_level_source_pages_do_not_leak_to_unrelated_paragraphs() -> None:
    shared_para = "If you have not committed this step to memory, stop now and memorize it."
    unique_p1_a = "First unique paragraph that belongs strictly to page one alone."
    unique_p1_b = "Second unique paragraph on page one that must land in a separate chunk."
    unique_p2 = "Unique discussion paragraph belonging exclusively to page two."

    # Place shared_para in the page interior (outside the 3-line header/footer boundary
    # window) so preprocessing treats it as an exact duplicate paragraph rather than a header.
    raw_pages = [
        {
            "document_name": "manual.pdf",
            "page_number": 1,
            "text": "\n".join(
                [
                    "Page One Intro Line A.",
                    "Page One Intro Line B.",
                    "Page One Intro Line C.",
                    "",
                    shared_para,
                    "",
                    unique_p1_a,
                    "",
                    unique_p1_b,
                    "",
                    "Page One Footer Line A.",
                    "Page One Footer Line B.",
                    "Page One Footer Line C.",
                ]
            ),
            "needs_inspection": False,
        },
        {
            "document_name": "manual.pdf",
            "page_number": 2,
            "text": "\n".join(
                [
                    "Page Two Intro Line A.",
                    "Page Two Intro Line B.",
                    "Page Two Intro Line C.",
                    "",
                    shared_para,
                    "",
                    unique_p2,
                    "",
                    "Page Two Footer Line A.",
                    "Page Two Footer Line B.",
                    "Page Two Footer Line C.",
                ]
            ),
            "needs_inspection": False,
        },
    ]
    preprocessed = preprocess_pages(raw_pages).pages
    # Page 1's page-level source_pages is [1, 2], even though only shared_para appeared on page 2.
    assert preprocessed[0]["source_pages"] == [1, 2]

    # Budget 100 puts each paragraph into its own chunk so provenance isolation is crystal clear.
    chunks = chunk_pages_recursive(preprocessed, chunk_size=100, overlap=0)
    page1_chunks = [c for c in chunks if c["page_number"] == 1]
    assert len(page1_chunks) == 5

    # Only the chunk holding shared_para (p1_para2) inherits [1, 2]; all others keep ONLY [1].
    assert page1_chunks[0]["source_pages"] == [1]
    assert page1_chunks[0]["paragraph_source_pages"] == {"p1_para1": [1]}
    assert page1_chunks[1]["source_pages"] == [1, 2]
    assert page1_chunks[1]["paragraph_source_pages"] == {"p1_para2": [1, 2]}
    assert page1_chunks[2]["source_pages"] == [1]
    assert page1_chunks[2]["paragraph_source_pages"] == {"p1_para3": [1]}
    assert page1_chunks[3]["source_pages"] == [1]
    assert page1_chunks[3]["paragraph_source_pages"] == {"p1_para4": [1]}
    assert page1_chunks[4]["source_pages"] == [1]
    assert page1_chunks[4]["paragraph_source_pages"] == {"p1_para5": [1]}

    # Verify exact offsets into cleaned text for every chunk.
    pages_by_num = {p["page_number"]: p for p in preprocessed}
    for chunk in chunks:
        page_text = pages_by_num[chunk["page_number"]]["text"]
        assert page_text[chunk["start_char"] : chunk["end_char"]] == chunk["text"]


def test_exact_offsets_with_crlf_and_optional_v2_overlap() -> None:
    # Raw CRLF input still produces accurate offsets within original page text.
    crlf_page = _make_page(1, "Line one\r\nline two.\r\n\r\nSecond para.")
    chunks_crlf = chunk_pages_recursive([crlf_page], chunk_size=30, overlap=0)
    assert len(chunks_crlf) == 2
    assert crlf_page["text"][chunks_crlf[0]["start_char"] : chunks_crlf[0]["end_char"]] == "Line one\r\nline two."
    assert crlf_page["text"][chunks_crlf[1]["start_char"] : chunks_crlf[1]["end_char"]] == "Second para."

    # Optional overlap > 0 enforces chunk_size strictly and advances forward without looping.
    prose = " ".join(f"Sentence {i} contains enough text to fill space." for i in range(1, 12))
    overlap_chunks = chunk_pages_recursive([_make_page(1, prose)], chunk_size=140, overlap=40)
    assert len(overlap_chunks) >= 4
    assert all(len(c["text"]) <= 140 for c in overlap_chunks)
    for left, right in zip(overlap_chunks, overlap_chunks[1:]):
        assert right["start_char"] > left["start_char"]


def test_cli_supports_v1_backward_compat_v2_comparison_and_downstream_loading(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "pages_cleaned.json"
    v1_out = tmp_path / "chunks_v1.json"
    v2_out = tmp_path / "chunks_v2.json"

    shared = "Repeated admonition paragraph with enough characters to track provenance."
    pages = [
        _make_page(
            1,
            f"Introduction to Step 1\n\n{shared}\n\nUnique follow-up paragraph on page one.",
            source_pages=[1, 2],
            exact_duplicates=[
                {
                    "paragraph_hash": hash_paragraph(shared),
                    "canonical_page": 1,
                    "source_pages": [1, 2],
                    "occurrence_count": 2,
                    "text_preview": shared,
                }
            ],
        ),
        _make_page(2, ""),
        _make_page(3, "Page three closing notes."),
    ]
    input_path.write_text(json.dumps(pages, indent=2) + "\n", encoding="utf-8")

    # 1. Backward-compatible V1 default invocation (no --strategy flag).
    v1_run = subprocess.run(
        [sys.executable, "-m", "app.chunking", str(input_path), "--output", str(v1_out)],
        capture_output=True,
        text=True,
    )
    assert v1_run.returncode == 0, v1_run.stderr
    assert "Total chunks:" in v1_run.stdout
    v1_saved = json.loads(v1_out.read_text(encoding="utf-8"))
    assert "strategy" not in v1_saved[0]

    # 2. V2 recursive strategy with page inspection and V1-vs-V2 comparison.
    v2_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.chunking",
            str(input_path),
            "--strategy",
            "recursive",
            "--output",
            str(v2_out),
            "--page",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert v2_run.returncode == 0, v2_run.stderr
    assert "=== V2 Recursive Chunking Summary ===" in v2_run.stdout
    assert "Oversized paragraphs requiring splitting:" in v2_run.stdout
    assert "Fallback strategy usage (chunks):" in v2_run.stdout
    assert "Chunks below 100 characters:" in v2_run.stdout
    assert "=== V1 vs V2 Comparison (same input) ===" in v2_run.stdout
    assert "=== Page 1 Inspection" in v2_run.stdout
    assert "paragraph_ids:" in v2_run.stdout
    assert "paragraph_source_pages:" in v2_run.stdout

    # 3. Saved V2 JSON loads cleanly through existing downstream embeddings/indexing validators.
    loaded_chunks, _ = load_chunks(v2_out)
    assert len(loaded_chunks) == 2
    for chunk in loaded_chunks:
        meta = build_chunk_metadata(chunk)
        assert meta["document_name"] == "manual.pdf"
        assert meta["page_number"] in (1, 3)
