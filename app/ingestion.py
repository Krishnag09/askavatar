"""Extract page-level text from local PDF documents."""

from __future__ import annotations

import argparse
from os import PathLike
from pathlib import Path
from typing import TypedDict

import pymupdf

from app.cli import write_json


class PageTextRecord(TypedDict):
    """Text extracted from one PDF page."""

    document_name: str
    page_number: int
    text: str
    needs_inspection: bool


class PDFExtractionError(RuntimeError):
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


def main() -> None:
    """Run extraction and print a compact verification summary."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_path", help="Path to a local PDF file")
    parser.add_argument("--output", type=Path, help="Save page records as JSON")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    args = parser.parse_args()

    try:
        records = extract_pdf_text(args.pdf_path)
        if args.output is not None:
            write_json(args.output, records, source=Path(args.pdf_path), overwrite=args.overwrite)
            print(f"Saved pages to {args.output.expanduser()}")
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, PDFExtractionError, ValueError) as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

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


if __name__ == "__main__":
    main()
