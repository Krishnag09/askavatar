"""Extract text from local PDF, saved HTML, and timed SRT sources and ingest into ChromaDB."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from os import PathLike
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pymupdf

from app.cli import write_json
from app.sources import (
    SOURCE_TYPE_HTML,
    SOURCE_TYPE_PDF,
    SOURCE_TYPE_SRT,
    SUPPORTED_SOURCE_TYPES,
    PdfLocation,
    SourceDocument,
    SourceExtractionError,
    TextBlock,
    build_source_id,
    detect_source_type,
    extract_html_source,
    extract_srt_source,
    format_citation,
)


class PageTextRecord(TypedDict):
    """Text extracted from one PDF page."""

    document_name: str
    page_number: int
    text: str
    needs_inspection: bool


class IngestionResult(TypedDict):
    """Summary returned after extracting, chunking, embedding, and indexing a source."""

    source_id: str
    source_type: str
    title: str
    document_name: str
    block_count: int
    chunk_count: int
    upserted_count: int
    deleted_stale_count: int
    collection_count: int
    chunk_ids: list[str]
    canonical_url: NotRequired[str | None]


class PDFExtractionError(SourceExtractionError):
    """Raised when a PDF cannot be opened or read."""


def extract_pdf_text(pdf_path: str | PathLike[str]) -> list[PageTextRecord]:
    """Extract text from every page of a local PDF.

    Pages with no extractable text are retained in their original positions and
    marked with ``needs_inspection=True``. This flag is intentionally neutral:
    it does not imply that OCR is the correct next step.
    """

    path = Path(pdf_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise PDFExtractionError(f"PDF path is not a file: {path}")
    if path.suffix.lower() != ".pdf":
        raise PDFExtractionError(f"File is not a PDF: {path}")

    try:
        document = pymupdf.open(path, filetype="pdf")
    except Exception as exc:
        raise PDFExtractionError(f"Unable to open PDF '{path}': {exc}") from exc

    records: list[PageTextRecord] = []
    try:
        with document:
            if document.needs_pass:
                raise PDFExtractionError(
                    f"Unable to read PDF '{path}': the file is password-protected"
                )

            for page_index, page in enumerate(document):
                page_number = page_index + 1
                try:
                    text = page.get_text("text")
                except Exception as exc:
                    raise PDFExtractionError(
                        f"Unable to extract page {page_number} from PDF '{path}': {exc}"
                    ) from exc

                records.append(
                    {
                        "document_name": path.name,
                        "page_number": page_number,
                        "text": text,
                        "needs_inspection": not bool(text.strip()),
                    }
                )
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(f"Unable to read PDF '{path}': {exc}") from exc

    return records


def pdf_pages_to_source_document(
    pages: Iterable[dict],
    *,
    path: str | PathLike[str] | None = None,
    source_id: str | None = None,
    title: str | None = None,
) -> SourceDocument:
    """Adapt extracted PDF ``PageTextRecord``s into a shared ``SourceDocument``.

    Preserves exact 1-based page numbers and character spans within each page's
    extracted text while reusing the existing paragraph boundary logic.
    """
    from app.chunking import _extract_page_paragraph_spans
    from app.document_analysis import validate_page_records

    validated_pages = validate_page_records(pages)
    if not validated_pages:
        if path is None and source_id is None:
            raise SourceExtractionError("Cannot adapt an empty PDF page list without path or source_id")
        doc_name = Path(path).name if path is not None else (title or source_id or "document.pdf")
    else:
        doc_name = validated_pages[0]["document_name"]

    resolved_title = (
        title.strip() if isinstance(title, str) and title.strip() else doc_name
    )
    resolved_source_id = build_source_id(
        SOURCE_TYPE_PDF,
        path=path,
        source_id=source_id if source_id is not None else (None if path is not None else f"pdf:{doc_name}"),
    )

    blocks: list[TextBlock] = []
    for page in validated_pages:
        page_number = page["page_number"]
        for span in _extract_page_paragraph_spans(page):
            location: PdfLocation = {
                "kind": "pdf",
                "page_number": page_number,
                "start_char": span.start_char,
                "end_char": span.end_char,
            }
            block_index = len(blocks)
            blocks.append(
                {
                    "block_id": f"{resolved_source_id}:b{block_index}",
                    "block_index": block_index,
                    "source_id": resolved_source_id,
                    "source_type": SOURCE_TYPE_PDF,
                    "title": resolved_title,
                    "text": span.text,
                    "location": location,
                }
            )

    return {
        "source_id": resolved_source_id,
        "source_type": SOURCE_TYPE_PDF,
        "title": resolved_title,
        "document_name": doc_name,
        "blocks": blocks,
    }


def extract_pdf_source(
    pdf_path: str | PathLike[str],
    *,
    source_id: str | None = None,
    title: str | None = None,
) -> SourceDocument:
    """Extract a local PDF into the shared ``SourceDocument`` representation."""
    pages = extract_pdf_text(pdf_path)
    return pdf_pages_to_source_document(
        pages,
        path=pdf_path,
        source_id=source_id,
        title=title,
    )


def extract_source(
    source_path: str | PathLike[str],
    *,
    source_type: str | None = None,
    source_id: str | None = None,
    title: str | None = None,
    canonical_url: str | None = None,
) -> SourceDocument:
    """Extract any supported local source (``.pdf``, ``.html``/``.htm``, ``.srt``)."""
    resolved_type = source_type if source_type is not None else detect_source_type(source_path)
    if resolved_type not in SUPPORTED_SOURCE_TYPES:
        raise SourceExtractionError(f"Unsupported source_type {resolved_type!r}")

    if resolved_type == SOURCE_TYPE_PDF:
        return extract_pdf_source(source_path, source_id=source_id, title=title)
    if resolved_type == SOURCE_TYPE_HTML:
        return extract_html_source(
            source_path,
            source_id=source_id,
            title=title,
            canonical_url=canonical_url,
        )
    return extract_srt_source(source_path, source_id=source_id, title=title)


def ingest_source(
    source_path: str | PathLike[str],
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    max_srt_gap_ms: int | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    title: str | None = None,
    canonical_url: str | None = None,
    embedder: Callable[[Sequence[dict]], np.ndarray] | None = None,
    replace_existing: bool = True,
) -> IngestionResult:
    """Extract, chunk, embed, and index a local PDF, HTML, or SRT source into ChromaDB.

    Extraction and validation run completely before embedding or Chroma writes,
    so empty inputs or malformed SRT files fail without indexing partial chunks.
    When ``replace_existing=True``, re-importing an updated version of the same
    ``source_id`` removes stale chunks left behind by earlier imports.
    """
    from app.chunking import (
        DEFAULT_CHUNK_SIZE,
        DEFAULT_SRT_GAP_MS,
        DEFAULT_V2_OVERLAP,
        chunk_source_document,
    )
    from app.embeddings import embed_chunks
    from app.indexing import index_chunks_with_stats
    from app.vector_store import COLLECTION_NAME

    source_doc = extract_source(
        source_path,
        source_type=source_type,
        source_id=source_id,
        title=title,
        canonical_url=canonical_url,
    )
    if not source_doc["blocks"]:
        raise SourceExtractionError(
            f"No extractable text blocks found in {source_doc['source_type']} source '{source_path}'"
        )

    chunks = chunk_source_document(
        source_doc,
        chunk_size=DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size,
        overlap=DEFAULT_V2_OVERLAP if overlap is None else overlap,
        max_srt_gap_ms=DEFAULT_SRT_GAP_MS if max_srt_gap_ms is None else max_srt_gap_ms,
    )
    if not chunks:
        raise SourceExtractionError(
            f"No chunks produced for {source_doc['source_type']} source '{source_path}'"
        )

    embeddings = embedder(chunks) if embedder is not None else embed_chunks(chunks)
    target_collection = COLLECTION_NAME if collection_name is None else collection_name
    collection, upserted_count, deleted_stale_count = index_chunks_with_stats(
        chunks,
        embeddings,
        persist_dir=persist_dir,
        collection_name=target_collection,
        replace_existing_sources=replace_existing,
    )

    result: IngestionResult = {
        "source_id": source_doc["source_id"],
        "source_type": source_doc["source_type"],
        "title": source_doc["title"],
        "document_name": source_doc["document_name"],
        "block_count": len(source_doc["blocks"]),
        "chunk_count": len(chunks),
        "upserted_count": upserted_count,
        "deleted_stale_count": deleted_stale_count,
        "collection_count": collection.count(),
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
    }
    if source_doc.get("canonical_url") is not None:
        result["canonical_url"] = source_doc["canonical_url"]
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Run extraction and print a compact verification summary."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pdf_path",
        help="Path to a local PDF, saved HTML, or timed SRT file",
    )
    parser.add_argument("--output", type=Path, help="Save extracted records as JSON")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    parser.add_argument(
        "--format",
        choices=("auto", "pages", "source"),
        default="auto",
        help=(
            "Output format: 'auto' saves legacy page records for PDFs and normalized "
            "SourceDocument blocks for HTML/SRT; 'pages' forces PDF page records; "
            "'source' always saves normalized SourceDocument blocks"
        ),
    )
    parser.add_argument(
        "--source-type",
        choices=SUPPORTED_SOURCE_TYPES,
        default=None,
        help="Override source type auto-detection from file extension",
    )
    parser.add_argument("--source-id", default=None, help="Explicit stable source ID")
    parser.add_argument("--title", default=None, help="Override extracted source title")
    args = parser.parse_args(argv)

    source_path = Path(args.pdf_path)
    try:
        detected_type = (
            args.source_type
            if args.source_type is not None
            else (
                SOURCE_TYPE_PDF
                if args.format == "pages"
                else detect_source_type(source_path)
            )
        )
        use_legacy_pdf_pages = detected_type == SOURCE_TYPE_PDF and args.format in ("auto", "pages")
        if args.format == "pages" and detected_type != SOURCE_TYPE_PDF:
            raise SourceExtractionError("--format pages is only supported for PDF files")

        if use_legacy_pdf_pages:
            records = extract_pdf_text(source_path)
            if args.output is not None:
                write_json(args.output, records, source=source_path, overwrite=args.overwrite)
                print(f"Saved pages to {args.output.expanduser()}")
        else:
            source_doc = extract_source(
                source_path,
                source_type=detected_type,
                source_id=args.source_id,
                title=args.title,
            )
            if args.output is not None:
                write_json(args.output, source_doc, source=source_path, overwrite=args.overwrite)
                print(f"Saved source blocks to {args.output.expanduser()}")
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, SourceExtractionError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    if use_legacy_pdf_pages:
        print(f"Total pages: {len(records)}")
        first_non_empty = next(
            (record for record in records if not record["needs_inspection"]), None
        )
        if first_non_empty is None:
            print("No extractable text found; all pages need inspection.")
        else:
            preview = " ".join(first_non_empty["text"].split())[:200]
            print(f"First non-empty page: {first_non_empty['page_number']}")
            print(f"Preview: {preview}")

        flagged_pages = [
            str(record["page_number"])
            for record in records
            if record["needs_inspection"]
        ]
        if flagged_pages:
            print(f"Pages needing inspection: {', '.join(flagged_pages)}")
        return

    print(f"Source ID: {source_doc['source_id']}")
    print(f"Source type: {source_doc['source_type']}")
    print(f"Title: {source_doc['title']}")
    if source_doc.get("canonical_url"):
        print(f"Canonical URL: {source_doc['canonical_url']}")
    print(f"Total blocks: {len(source_doc['blocks'])}")
    if not source_doc["blocks"]:
        print("No extractable text blocks found.")
    else:
        first_block = source_doc["blocks"][0]
        first_citation = format_citation(
            title=source_doc["title"],
            source_type=source_doc["source_type"],
            locations=[first_block["location"]],
            canonical_url=source_doc.get("canonical_url"),
        )
        preview = " ".join(first_block["text"].split())[:200]
        print(f"First location: {first_citation}")
        print(f"Preview: {preview}")


if __name__ == "__main__":
    main()
