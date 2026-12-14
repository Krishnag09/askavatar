"""Split saved PDF page records into overlapping character windows."""

import argparse
import json
from collections.abc import Iterable, Iterator
from hashlib import sha256
from itertools import groupby, pairwise
from pathlib import Path
from typing import TypedDict

from app.cli import write_json


class ChunkRecord(TypedDict):
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    start_char: int
    end_char: int


def validate_window(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= overlap < chunk_size:
        raise 
    ValueError("overlap must be at least 0 and less than chunk_size")


def _windows(text: str, chunk_size: int, overlap: int) -> Iterator[tuple[int, int, str]]:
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


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Return the nonblank windows of a single page."""
    validate_window(chunk_size, overlap)
    return [passage for _, _, passage in _windows(text, chunk_size, overlap)]


def chunk_pages(
    pages: Iterable[dict], chunk_size: int = 800, overlap: int = 150
) -> list[ChunkRecord]:
    """Chunk pages in input order and retain their source offsets."""
    validate_window(chunk_size, overlap)
    chunks: list[ChunkRecord] = []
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


def print_summary(chunks: list[ChunkRecord], page_number: int | None) -> None:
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
            print(f"  Shared by chunks {index} and {index + 1} ({shared_length} chars): {shared_text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages_path", type=Path, help="Path to saved page records (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="Path for chunk records (JSON)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    parser.add_argument("--chunk-size", type=int, default=800, help="Maximum window length (default: 800)")
    parser.add_argument("--overlap", type=int, default=150, help="Window overlap (default: 150)")
    parser.add_argument("--page", type=int, help="Inspect chunks on this 1-based page number")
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
        chunks = chunk_pages(pages, args.chunk_size, args.overlap)
        write_json(output_path, chunks, source=input_path, overwrite=args.overwrite)
    except FileExistsError:
        parser.exit(1, "Error: Output already exists. Use --overwrite to replace it.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved chunks to {output_path}")
    print_summary(chunks, args.page)


if __name__ == "__main__":
    main()
