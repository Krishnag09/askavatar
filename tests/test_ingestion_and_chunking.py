"""Offline tests for PDF ingestion, chunking, and fixture sanity."""

import json
from itertools import pairwise
from pathlib import Path

from app.chunking import chunk_pages
from app.ingestion import extract_pdf_text

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_PDF = FIXTURES_DIR / "sample_manual.pdf"
EVAL_QUESTIONS = FIXTURES_DIR / "eval_questions.json"


def test_extract_sample_pdf_pages_and_blank_detection() -> None:
    pages = extract_pdf_text(SAMPLE_PDF)

    assert len(pages) == 5
    assert [page["page_number"] for page in pages] == [1, 2, 3, 4, 5]
    assert all(page["document_name"] == "sample_manual.pdf" for page in pages)

    # Page 2 is intentionally blank and flagged for inspection.
    assert pages[1]["needs_inspection"] is True
    assert pages[1]["text"].strip() == ""
    assert all(not pages[i]["needs_inspection"] for i in (0, 2, 3, 4))

    # Page 5 preserves Unicode punctuation and worksheet text.
    assert "“Prepare once, check twice”" in pages[4]["text"]
    assert "—" in pages[4]["text"]
    assert "____" in pages[4]["text"]


def test_chunk_sample_pdf_overlap_and_stability() -> None:
    pages = extract_pdf_text(SAMPLE_PDF)
    chunks_first = chunk_pages(pages, chunk_size=800, overlap=150)
    chunks_second = chunk_pages(pages, chunk_size=800, overlap=150)

    # Deterministic chunk IDs across repeated runs.
    assert [c["chunk_id"] for c in chunks_first] == [c["chunk_id"] for c in chunks_second]

    # Blank page 2 produces zero chunks; long page 3 produces multiple overlapping chunks.
    assert [c for c in chunks_first if c["page_number"] == 2] == []
    page3_chunks = [c for c in chunks_first if c["page_number"] == 3]
    assert len(page3_chunks) >= 3

    for left, right in pairwise(page3_chunks):
        shared_len = left["end_char"] - right["start_char"]
        assert shared_len == 150
        assert left["text"][-shared_len:] == right["text"][:shared_len]


def test_eval_questions_fixture_structure() -> None:
    questions = json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8"))
    assert len(questions) >= 5

    question_types = {item["type"] for item in questions}
    assert {"direct", "paraphrase", "out_of_scope"}.issubset(question_types)

    for item in questions:
        assert isinstance(item["id"], str) and item["id"]
        assert isinstance(item["question"], str) and item["question"].strip()
        if item["type"] == "out_of_scope":
            assert item["expected_page"] is None
        else:
            assert item["expected_page"] in (1, 3, 4, 5)
            assert item["expected_keywords"]
