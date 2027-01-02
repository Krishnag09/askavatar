"""Offline extraction, chunking, indexing, and retrieval tests for AA-002 multi-format ingestion."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import blake2b
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from app.chunking import chunk_pages, chunk_pages_recursive, chunk_source_document
from app.cli import write_json
from app.embeddings import load_chunks
from app.ingestion import extract_pdf_text, extract_source, ingest_source
from app.retrieval import retrieve_chunks
from app.sources import SourceExtractionError, parse_html_source, parse_srt_source
from app.vector_store import get_chunks_collection

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_PDF = FIXTURES_DIR / "sample_manual.pdf"
RAIN_GARDEN_HTML = FIXTURES_DIR / "rain-garden.html"
GREENHOUSE_SRT = FIXTURES_DIR / "greenhouse-demo.srt"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _offline_text_vector(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic local feature-hashed unit vector for offline retrieval tests."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    features: list[str] = []
    for token in tokens:
        features.append(token)
        if len(token) >= 5:
            # Add short stem/prefix grams so inflections like inspect/inspected match.
            features.append(token[:5])
    for feature in features:
        digest = blake2b(feature.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "little") % dim
        vec[bucket] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


def _mock_embed_chunks(chunks: Sequence[dict]) -> np.ndarray:
    return np.vstack([_offline_text_vector(chunk["text"]) for chunk in chunks]).astype(np.float32)


# ---------------------------------------------------------------------------
# Extraction & Chunking Checks (offline, no vector store)
# ---------------------------------------------------------------------------


def test_extract_html_fixture_locations_and_canonical_url() -> None:
    source_doc = extract_source(RAIN_GARDEN_HTML)

    assert source_doc["source_type"] == "html"
    assert source_doc["title"] == "Cedar Lane Rain Garden"
    assert source_doc["document_name"] == "rain-garden.html"
    assert source_doc["canonical_url"] == "https://example.test/cedar-lane-rain-garden"
    assert source_doc["source_id"].startswith("html:")
    assert len(source_doc["blocks"]) == 2

    first_block, second_block = source_doc["blocks"]
    assert first_block["text"] == "Inspect the overflow grate every 18 days during the trial."
    assert first_block["location"] == {
        "kind": "html",
        "section": "Overflow inspection",
        "paragraph_index": 1,
        "section_path": ["Overflow inspection"],
    }
    assert first_block["canonical_url"] == "https://example.test/cedar-lane-rain-garden"

    assert second_block["text"] == "The spare grate is kept in locker B4."
    assert second_block["location"] == {
        "kind": "html",
        "section": "Equipment storage",
        "paragraph_index": 1,
        "section_path": ["Equipment storage"],
    }

    chunks = chunk_source_document(source_doc)
    assert len(chunks) == 2
    assert "page_number" not in chunks[0]
    assert chunks[0]["citation"] == "Cedar Lane Rain Garden, section Overflow inspection, paragraph 1"
    assert chunks[0]["locations"] == [first_block["location"]]
    assert chunks[1]["citation"] == "Cedar Lane Rain Garden, section Equipment storage, paragraph 1"
    assert chunks[1]["locations"] == [second_block["location"]]
    assert chunks[0]["next_chunk_id"] == chunks[1]["chunk_id"]
    assert chunks[1]["prev_chunk_id"] == chunks[0]["chunk_id"]


def test_html_multi_paragraph_chunk_retains_all_contributing_locations() -> None:
    html_text = """<!doctype html>
    <html>
      <head><title>Garden Maintenance</title></head>
      <body>
        <article>
          <h1>Garden Maintenance</h1>
          <h2>Seasonal checks</h2>
          <p>Clear leaves from the inlet basin before autumn rains.</p>
          <p>Confirm the gravel apron drains within two hours.</p>
        </article>
      </body>
    </html>
    """
    source_doc = parse_html_source(
        html_text,
        document_name="maintenance.html",
        source_id="html:maintenance",
    )
    chunks = chunk_source_document(source_doc, chunk_size=800)

    assert len(chunks) == 1
    assert chunks[0]["locations"] == [
        {
            "kind": "html",
            "section": "Seasonal checks",
            "paragraph_index": 1,
            "section_path": ["Seasonal checks"],
        },
        {
            "kind": "html",
            "section": "Seasonal checks",
            "paragraph_index": 2,
            "section_path": ["Seasonal checks"],
        },
    ]
    assert chunks[0]["citation"] == "Garden Maintenance, section Seasonal checks, paragraphs 1–2"


def test_extract_srt_fixture_timestamps_speakers_and_combined_cue_locations() -> None:
    source_doc = extract_source(GREENHOUSE_SRT)

    assert source_doc["source_type"] == "srt"
    assert source_doc["title"] == "greenhouse-demo"
    assert source_doc["document_name"] == "greenhouse-demo.srt"
    assert len(source_doc["blocks"]) == 3

    cue1, cue2, cue3 = source_doc["blocks"]
    assert cue1["location"] == {
        "kind": "srt",
        "cue_index": 1,
        "start_ms": 4000,
        "end_ms": 8000,
        "start_timestamp": "00:04.000",
        "end_timestamp": "00:08.000",
        "speaker": "Maya",
    }
    assert cue2["location"] == {
        "kind": "srt",
        "cue_index": 2,
        "start_ms": 192000,
        "end_ms": 199500,
        "start_timestamp": "03:12.000",
        "end_timestamp": "03:19.500",
        "speaker": "Maya",
    }
    assert cue3["location"] == {
        "kind": "srt",
        "cue_index": 3,
        "start_ms": 199500,
        "end_ms": 206000,
        "start_timestamp": "03:19.500",
        "end_timestamp": "03:26.000",
        "speaker": "Maya",
    }

    chunks = chunk_source_document(source_doc)
    assert len(chunks) == 2
    assert "page_number" not in chunks[1]

    calibration_chunk = chunks[1]
    assert "11 seconds" in calibration_chunk["text"]
    assert "after the amber light blinks twice" in calibration_chunk["text"]
    assert calibration_chunk["locations"] == [cue2["location"], cue3["location"]]
    assert calibration_chunk["citation"] == "greenhouse-demo, 03:12.000–03:26.000 (cues 2–3)"


def test_extract_pdf_source_preserves_page_numbers_and_exact_char_spans() -> None:
    pages = extract_pdf_text(SAMPLE_PDF)
    page_text_by_num = {page["page_number"]: page["text"] for page in pages}

    source_doc = extract_source(SAMPLE_PDF)
    assert source_doc["source_type"] == "pdf"
    assert source_doc["document_name"] == "sample_manual.pdf"
    assert all(block["location"]["page_number"] != 2 for block in source_doc["blocks"])

    for block in source_doc["blocks"]:
        loc = block["location"]
        assert loc["kind"] == "pdf"
        page_text = page_text_by_num[loc["page_number"]]
        assert page_text[loc["start_char"] : loc["end_char"]] == block["text"]

    chunks = chunk_source_document(source_doc)
    assert chunks
    for chunk in chunks:
        assert chunk["source_type"] == "pdf"
        assert chunk["page_number"] == chunk["locations"][0]["page_number"]
        assert all(loc["page_number"] == chunk["page_number"] for loc in chunk["locations"])
        assert chunk["start_char"] == chunk["locations"][0]["start_char"]
        assert chunk["end_char"] == chunk["locations"][-1]["end_char"]

    boil_chunks = [c for c in chunks if "2,000 meters" in c["text"]]
    assert len(boil_chunks) == 1
    assert boil_chunks[0]["page_number"] == 4
    assert boil_chunks[0]["citation"] == "sample_manual.pdf, page 4"


def test_pdf_cli_compatibility_and_multiformat_cli_extraction(tmp_path: Path) -> None:
    # 1. Existing PDF CLI defaults still emit legacy PageTextRecord JSON and expected output.
    pdf_pages_out = tmp_path / "pages.json"
    pdf_cli = subprocess.run(
        [sys.executable, "-m", "app.ingestion", str(SAMPLE_PDF), "--output", str(pdf_pages_out)],
        capture_output=True,
        text=True,
    )
    assert pdf_cli.returncode == 0, pdf_cli.stderr
    assert "Total pages: 5" in pdf_cli.stdout
    assert "Pages needing inspection: 2" in pdf_cli.stdout

    saved_pages = json.loads(pdf_pages_out.read_text(encoding="utf-8"))
    assert isinstance(saved_pages, list) and len(saved_pages) == 5
    # Legacy V1 and V2 chunking remain fully compatible with saved PDF page records.
    v1_from_saved = chunk_pages(saved_pages, chunk_size=800, overlap=150)
    v1_direct = chunk_pages(extract_pdf_text(SAMPLE_PDF), chunk_size=800, overlap=150)
    assert [c["chunk_id"] for c in v1_from_saved] == [c["chunk_id"] for c in v1_direct]
    v2_from_saved = chunk_pages_recursive(saved_pages, chunk_size=800, overlap=0)
    assert len(v2_from_saved) > 0

    # 2. HTML and SRT CLI extraction emit normalized SourceDocument JSON accepted by app.chunking.
    html_blocks_out = tmp_path / "rain_garden_blocks.json"
    html_chunks_out = tmp_path / "rain_garden_chunks.json"
    html_cli = subprocess.run(
        [sys.executable, "-m", "app.ingestion", str(RAIN_GARDEN_HTML), "--output", str(html_blocks_out)],
        capture_output=True,
        text=True,
    )
    assert html_cli.returncode == 0, html_cli.stderr
    assert "Source type: html" in html_cli.stdout
    assert "Canonical URL: https://example.test/cedar-lane-rain-garden" in html_cli.stdout

    chunk_cli = subprocess.run(
        [sys.executable, "-m", "app.chunking", str(html_blocks_out), "--output", str(html_chunks_out)],
        capture_output=True,
        text=True,
    )
    assert chunk_cli.returncode == 0, chunk_cli.stderr
    loaded_html_chunks, _ = load_chunks(html_chunks_out)
    assert len(loaded_html_chunks) == 2
    assert loaded_html_chunks[0]["citation"] == "Cedar Lane Rain Garden, section Overflow inspection, paragraph 1"


def test_empty_inputs_and_malformed_srt_extraction_validation() -> None:
    empty_html = parse_html_source("<html><body></body></html>", document_name="empty.html", source_id="html:empty")
    assert empty_html["blocks"] == []
    assert chunk_source_document(empty_html) == []

    empty_srt = parse_srt_source("   \n\n  ", document_name="empty.srt", source_id="srt:empty")
    assert empty_srt["blocks"] == []
    assert chunk_source_document(empty_srt) == []

    malformed_srt = GREENHOUSE_SRT.read_text(encoding="utf-8").replace(
        "00:03:12,000 --> 00:03:19,500",
        "00:03:12,000 --> 00:03:11,000",
    )
    with pytest.raises(SourceExtractionError, match="Invalid SRT timestamp range in cue 2"):
        parse_srt_source(malformed_srt, document_name="broken.srt", source_id="srt:broken")


# ---------------------------------------------------------------------------
# Indexing & Retrieval Checks (mocked embeddings + temporary Chroma collection)
# ---------------------------------------------------------------------------


def test_mixed_source_ingestion_and_retrieval_exact_facts_and_citations(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_aa002"
    collection_name = "aa002_mixed_test"

    pdf_result = ingest_source(
        SAMPLE_PDF,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )
    html_result = ingest_source(
        RAIN_GARDEN_HTML,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )
    srt_result = ingest_source(
        GREENHOUSE_SRT,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )

    collection = get_chunks_collection(chroma_dir, collection_name=collection_name)
    assert collection.count() == pdf_result["chunk_count"] + html_result["chunk_count"] + srt_result["chunk_count"]

    # Also verify load_chunks supports mixed multi-format JSON chunk files offline.
    mixed_chunks = (
        chunk_source_document(extract_source(SAMPLE_PDF))
        + chunk_source_document(extract_source(RAIN_GARDEN_HTML))
        + chunk_source_document(extract_source(GREENHOUSE_SRT))
    )
    mixed_chunks_path = tmp_path / "mixed_chunks.json"
    write_json(mixed_chunks_path, mixed_chunks, source=SAMPLE_PDF, overwrite=True)
    reloaded, _ = load_chunks(mixed_chunks_path)
    assert len(reloaded) == len(mixed_chunks)

    with patch("app.retrieval.embed_question", side_effect=_offline_text_vector):
        # 1. HTML article question
        html_matches = retrieve_chunks(
            "How often should the overflow grate be inspected?",
            top_k=3,
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        top_html = html_matches[0]
        assert "every 18 days" in top_html["text"]
        assert top_html["metadata"]["source_type"] == "html"
        assert top_html["metadata"]["canonical_url"] == "https://example.test/cedar-lane-rain-garden"
        assert top_html["citation"] == "Cedar Lane Rain Garden, section Overflow inspection, paragraph 1"
        assert top_html["locations"] == [
            {
                "kind": "html",
                "section": "Overflow inspection",
                "paragraph_index": 1,
                "section_path": ["Overflow inspection"],
            }
        ]

        # 2. SRT transcript question
        srt_matches = retrieve_chunks(
            "How long should I hold the blue calibration button, and when should I release it?",
            top_k=3,
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        top_srt = srt_matches[0]
        assert "11 seconds" in top_srt["text"]
        assert "after the amber light blinks twice" in top_srt["text"]
        assert top_srt["metadata"]["source_type"] == "srt"
        assert top_srt["citation"] == "greenhouse-demo, 03:12.000–03:26.000 (cues 2–3)"
        assert [loc["cue_index"] for loc in top_srt["locations"]] == [2, 3]
        assert top_srt["locations"][0]["start_timestamp"] == "03:12.000"
        assert top_srt["locations"][1]["end_timestamp"] == "03:26.000"
        assert all(loc.get("speaker") == "Maya" for loc in top_srt["locations"])

        # 3. PDF regression question
        pdf_matches = retrieve_chunks(
            "How long should water be brought to a full rolling boil above 2,000 meters?",
            top_k=3,
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        top_pdf = pdf_matches[0]
        assert "3 minutes" in top_pdf["text"]
        assert "2,000 meters" in top_pdf["text"]
        assert top_pdf["metadata"]["source_type"] == "pdf"
        assert top_pdf["metadata"]["page_number"] == 4
        assert top_pdf["citation"] == "sample_manual.pdf, page 4"
        assert all(loc["kind"] == "pdf" and loc["page_number"] == 4 for loc in top_pdf["locations"])
        page4_text = extract_pdf_text(SAMPLE_PDF)[3]["text"]
        for loc in top_pdf["locations"]:
            assert page4_text[loc["start_char"] : loc["end_char"]] in top_pdf["text"]


def test_repeat_import_no_duplicates_and_replacement_removes_stale_chunks(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_replace"
    collection_name = "aa002_replace_test"

    article_path = tmp_path / "rain-garden.html"
    article_path.write_text(RAIN_GARDEN_HTML.read_text(encoding="utf-8"), encoding="utf-8")

    # Seed an unrelated SRT source to confirm replacement is strictly scoped by source_id.
    srt_result = ingest_source(
        GREENHOUSE_SRT,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )

    first = ingest_source(
        article_path,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )
    assert first["chunk_count"] == 2
    assert first["deleted_stale_count"] == 0
    assert first["collection_count"] == srt_result["chunk_count"] + 2

    # Repeat import of the unchanged file produces no duplicates and deletes nothing.
    repeat = ingest_source(
        article_path,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )
    assert repeat["chunk_ids"] == first["chunk_ids"]
    assert repeat["deleted_stale_count"] == 0
    assert repeat["collection_count"] == first["collection_count"]

    # Replace fact 18 -> 24 and re-import: old text must disappear completely.
    updated_html = article_path.read_text(encoding="utf-8").replace("every 18 days", "every 24 days")
    article_path.write_text(updated_html, encoding="utf-8")

    replaced = ingest_source(
        article_path,
        persist_dir=chroma_dir,
        collection_name=collection_name,
        embedder=_mock_embed_chunks,
    )
    assert replaced["source_id"] == first["source_id"]
    assert replaced["deleted_stale_count"] == 1
    assert replaced["collection_count"] == first["collection_count"]

    collection = get_chunks_collection(chroma_dir, collection_name=collection_name)
    all_records = collection.get(include=["documents", "metadatas"])
    all_docs = all_records["documents"]
    assert all("every 18 days" not in doc for doc in all_docs)
    assert any("every 24 days" in doc for doc in all_docs)
    # Unrelated SRT source remains intact.
    assert sum(1 for meta in all_records["metadatas"] if meta.get("source_type") == "srt") == srt_result["chunk_count"]

    with patch("app.retrieval.embed_question", side_effect=_offline_text_vector):
        matches = retrieve_chunks(
            "How often should the overflow grate be inspected?",
            top_k=3,
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        assert "every 24 days" in matches[0]["text"]
        assert "every 18 days" not in matches[0]["text"]
        assert matches[0]["citation"] == "Cedar Lane Rain Garden, section Overflow inspection, paragraph 1"


def test_empty_input_and_malformed_srt_do_not_index_partial_source(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_invalid"
    collection_name = "aa002_invalid_test"

    embedder_calls = 0

    def counting_embedder(chunks: Sequence[dict]) -> np.ndarray:
        nonlocal embedder_calls
        embedder_calls += 1
        return _mock_embed_chunks(chunks)

    # 1. Empty HTML and empty SRT fail before embedding or writing to Chroma.
    empty_html_path = tmp_path / "empty.html"
    empty_html_path.write_text("<html><body></body></html>", encoding="utf-8")
    with pytest.raises(SourceExtractionError, match="No extractable text blocks"):
        ingest_source(
            empty_html_path,
            persist_dir=chroma_dir,
            collection_name=collection_name,
            embedder=counting_embedder,
        )

    empty_srt_path = tmp_path / "empty.srt"
    empty_srt_path.write_text("   \n", encoding="utf-8")
    with pytest.raises(SourceExtractionError, match="No extractable text blocks"):
        ingest_source(
            empty_srt_path,
            persist_dir=chroma_dir,
            collection_name=collection_name,
            embedder=counting_embedder,
        )

    # 2. Malformed SRT (cue 2 end timestamp 00:03:11,000 < start 00:03:12,000)
    #    reports the invalid range without indexing cue 1 or any partial source.
    bad_srt_path = tmp_path / "malformed-greenhouse-demo.srt"
    bad_srt_path.write_text(
        GREENHOUSE_SRT.read_text(encoding="utf-8").replace(
            "00:03:12,000 --> 00:03:19,500",
            "00:03:12,000 --> 00:03:11,000",
        ),
        encoding="utf-8",
    )
    with pytest.raises(SourceExtractionError, match="Invalid SRT timestamp range in cue 2"):
        ingest_source(
            bad_srt_path,
            persist_dir=chroma_dir,
            collection_name=collection_name,
            embedder=counting_embedder,
        )

    assert embedder_calls == 0
    collection = get_chunks_collection(chroma_dir, collection_name=collection_name)
    assert collection.count() == 0
