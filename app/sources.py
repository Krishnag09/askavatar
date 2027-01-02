"""Shared text-block representation and local source adapters for PDF, HTML, and SRT."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from html.parser import HTMLParser
import json
from os import PathLike
from pathlib import Path
import re
from typing import Any, Literal, NotRequired, TypedDict

SOURCE_TYPE_PDF = "pdf"
SOURCE_TYPE_HTML = "html"
SOURCE_TYPE_SRT = "srt"
SUPPORTED_SOURCE_TYPES: tuple[str, ...] = (
    SOURCE_TYPE_PDF,
    SOURCE_TYPE_HTML,
    SOURCE_TYPE_SRT,
)

_EXTENSION_TO_SOURCE_TYPE: dict[str, str] = {
    ".pdf": SOURCE_TYPE_PDF,
    ".html": SOURCE_TYPE_HTML,
    ".htm": SOURCE_TYPE_HTML,
    ".srt": SOURCE_TYPE_SRT,
}

_SRT_TIMESTAMP_LINE_RE = re.compile(
    r"^(?P<sh>\d{2,}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{2,}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{3})(?:\s+.*)?$"
)
_SRT_SPEAKER_RE = re.compile(r"^(?P<speaker>[A-Za-z][A-Za-z0-9 .'-]{0,40}):\s+(?P<body>.+)$")
_NON_SPEAKER_PREFIXES: frozenset[str] = frozenset({"http", "https", "mailto", "ftp", "note"})


class SourceExtractionError(RuntimeError):
    """Raised when a local source cannot be opened, parsed, or validated."""


class PdfLocation(TypedDict):
    """Location within a text-based PDF page."""

    kind: Literal["pdf"]
    page_number: int
    start_char: int
    end_char: int
    chapter: NotRequired[str | None]


class HtmlLocation(TypedDict):
    """Location within a saved HTML document."""

    kind: Literal["html"]
    section: str | None
    paragraph_index: int
    section_path: NotRequired[list[str]]


class SrtLocation(TypedDict):
    """Location of a single timed SRT subtitle cue."""

    kind: Literal["srt"]
    cue_index: int
    start_ms: int
    end_ms: int
    start_timestamp: str
    end_timestamp: str
    speaker: NotRequired[str | None]


SourceLocation = PdfLocation | HtmlLocation | SrtLocation


class TextBlock(TypedDict):
    """One ordered text block emitted by any source adapter."""

    block_id: str
    block_index: int
    source_id: str
    source_type: str
    title: str
    text: str
    location: SourceLocation
    canonical_url: NotRequired[str | None]


class SourceDocument(TypedDict):
    """Normalized extraction result shared across supported source formats."""

    source_id: str
    source_type: str
    title: str
    document_name: str
    canonical_url: NotRequired[str | None]
    blocks: list[TextBlock]


def detect_source_type(path: str | PathLike[str]) -> str:
    """Infer the supported source type from a local file extension."""
    resolved = Path(path)
    source_type = _EXTENSION_TO_SOURCE_TYPE.get(resolved.suffix.lower())
    if source_type is None:
        supported = ", ".join(sorted(_EXTENSION_TO_SOURCE_TYPE))
        raise SourceExtractionError(
            f"Unsupported source extension {resolved.suffix!r} for '{resolved}'. "
            f"Supported extensions: {supported}"
        )
    return source_type


def build_source_id(
    source_type: str,
    *,
    path: str | PathLike[str] | None = None,
    canonical_url: str | None = None,
    source_id: str | None = None,
) -> str:
    """Return a deterministic, content-independent source ID.

    Priority:
    1. Explicit ``source_id`` when provided.
    2. Normalized ``canonical_url`` when supplied (stable even if a saved HTML
       article is moved between folders).
    3. Resolved local file path (stable across repeated imports and in-place updates).
    """
    if source_type not in SUPPORTED_SOURCE_TYPES:
        raise ValueError(f"Unsupported source_type {source_type!r}")
    if source_id is not None:
        cleaned = source_id.strip()
        if not cleaned:
            raise ValueError("source_id must be a nonblank string")
        return cleaned
    if isinstance(canonical_url, str) and canonical_url.strip():
        digest = sha256(canonical_url.strip().encode("utf-8")).hexdigest()[:16]
        return f"{source_type}:{digest}"
    if path is not None:
        normalized_path = Path(path).expanduser().resolve().as_posix()
        digest = sha256(normalized_path.encode("utf-8")).hexdigest()[:16]
        return f"{source_type}:{digest}"
    raise ValueError("build_source_id requires source_id, canonical_url, or path")


def format_timestamp_ms(milliseconds: int) -> str:
    """Format non-negative milliseconds as ``MM:SS.mmm`` or ``HH:MM:SS.mmm``."""
    if type(milliseconds) is not int or milliseconds < 0:
        raise ValueError("milliseconds must be a non-negative integer")
    total_seconds, ms = divmod(milliseconds, 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"
    return f"{minutes:02d}:{seconds:02d}.{ms:03d}"


def format_citation(
    *,
    title: str,
    source_type: str,
    locations: Sequence[SourceLocation],
    canonical_url: str | None = None,
    page_number: int | None = None,
) -> str:
    """Build a human-readable citation string from source metadata and locations."""
    label = title.strip() if isinstance(title, str) and title.strip() else "unknown"

    if source_type == SOURCE_TYPE_PDF:
        pages = sorted(
            {
                loc["page_number"]
                for loc in locations
                if loc.get("kind") == SOURCE_TYPE_PDF and type(loc.get("page_number")) is int
            }
        )
        if not pages and type(page_number) is int and page_number >= 1:
            pages = [page_number]
        if not pages:
            return label
        if len(pages) == 1:
            return f"{label}, page {pages[0]}"
        if pages == list(range(pages[0], pages[-1] + 1)):
            return f"{label}, pages {pages[0]}–{pages[-1]}"
        return f"{label}, pages {', '.join(str(p) for p in pages)}"

    if source_type == SOURCE_TYPE_HTML:
        html_locs = [loc for loc in locations if loc.get("kind") == SOURCE_TYPE_HTML]
        if not html_locs:
            return label
        sections: list[str | None] = []
        for loc in html_locs:
            sec = loc.get("section")
            if sec not in sections:
                sections.append(sec)
        paragraphs = [
            loc["paragraph_index"]
            for loc in html_locs
            if type(loc.get("paragraph_index")) is int
        ]
        parts = [label]
        if len(sections) == 1:
            if sections[0]:
                parts.append(f"section {sections[0]}")
            if len(paragraphs) == 1:
                parts.append(f"paragraph {paragraphs[0]}")
            elif len(paragraphs) > 1:
                if paragraphs == list(range(paragraphs[0], paragraphs[-1] + 1)):
                    parts.append(f"paragraphs {paragraphs[0]}–{paragraphs[-1]}")
                else:
                    parts.append(f"paragraphs {', '.join(str(p) for p in paragraphs)}")
        else:
            named_sections = [sec for sec in sections if sec]
            if named_sections:
                parts.append(f"sections {', '.join(named_sections)}")
        return ", ".join(parts)

    if source_type == SOURCE_TYPE_SRT:
        srt_locs = [loc for loc in locations if loc.get("kind") == SOURCE_TYPE_SRT]
        if not srt_locs:
            return label
        start_ms = min(loc["start_ms"] for loc in srt_locs)
        end_ms = max(loc["end_ms"] for loc in srt_locs)
        start_ts = format_timestamp_ms(start_ms)
        end_ts = format_timestamp_ms(end_ms)
        cue_indices = [loc["cue_index"] for loc in srt_locs]
        if len(cue_indices) == 1:
            cue_part = f"cue {cue_indices[0]}"
        elif cue_indices == list(range(cue_indices[0], cue_indices[-1] + 1)):
            cue_part = f"cues {cue_indices[0]}–{cue_indices[-1]}"
        else:
            cue_part = f"cues {', '.join(str(c) for c in cue_indices)}"
        return f"{label}, {start_ts}–{end_ts} ({cue_part})"

    return label


def decode_chunk_locations(metadata: dict[str, Any]) -> list[SourceLocation]:
    """Decode structured ``locations`` from Chroma metadata, with PDF legacy fallback."""
    raw = metadata.get("locations")
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, dict)]  # type: ignore[misc]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, dict)]  # type: ignore[misc]

    page_number = metadata.get("page_number")
    if type(page_number) is int and page_number >= 1:
        start_char = metadata.get("start_char")
        end_char = metadata.get("end_char")
        loc: PdfLocation = {
            "kind": "pdf",
            "page_number": page_number,
            "start_char": start_char if type(start_char) is int else 0,
            "end_char": end_char if type(end_char) is int else 0,
        }
        return [loc]
    return []


def format_metadata_citation(metadata: dict[str, Any]) -> str:
    """Return a displayable citation for either AA-002 or legacy PDF Chroma metadata."""
    stored = metadata.get("citation")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()

    title = metadata.get("title") or metadata.get("document_name") or "unknown"
    source_type = metadata.get("source_type")
    if not isinstance(source_type, str) or source_type not in SUPPORTED_SOURCE_TYPES:
        source_type = SOURCE_TYPE_PDF
    locations = decode_chunk_locations(metadata)
    page_number = metadata.get("page_number")
    return format_citation(
        title=str(title),
        source_type=source_type,
        locations=locations,
        canonical_url=metadata.get("canonical_url") if isinstance(metadata.get("canonical_url"), str) else None,
        page_number=page_number if type(page_number) is int else None,
    )


def validate_source_document(source: dict[str, Any]) -> SourceDocument:
    """Validate a serialized or in-memory ``SourceDocument`` object."""
    if not isinstance(source, dict):
        raise ValueError("SourceDocument must be a JSON object")

    source_id = source.get("source_id")
    source_type = source.get("source_type")
    title = source.get("title")
    document_name = source.get("document_name")
    blocks = source.get("blocks")

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("SourceDocument requires a nonblank source_id")
    if source_type not in SUPPORTED_SOURCE_TYPES:
        raise ValueError(f"Unsupported source_type {source_type!r}")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("SourceDocument requires a nonblank title")
    if not isinstance(document_name, str) or not document_name.strip():
        raise ValueError("SourceDocument requires a nonblank document_name")
    if not isinstance(blocks, list):
        raise ValueError("SourceDocument requires a blocks list")

    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"Block {idx} must be a JSON object")
        if not isinstance(block.get("text"), str) or not block["text"].strip():
            raise ValueError(f"Block {idx} requires nonblank text")
        location = block.get("location")
        if not isinstance(location, dict) or location.get("kind") != source_type:
            raise ValueError(
                f"Block {idx} location kind must match source_type {source_type!r}"
            )
    return source  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Saved HTML Adapter (stdlib html.parser — no web scraping or external deps)
# ---------------------------------------------------------------------------


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


class _SavedHtmlParser(HTMLParser):
    """Extract title, canonical URL, headings, and ordered paragraphs from saved HTML."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
    _BLOCK_TAGS = frozenset({"p", "li", "blockquote", "pre"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.canonical_url: str | None = None
        self.first_h1: str | None = None
        self.has_article: bool = False

        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []

        self._article_depth = 0
        self._active_heading_level: int | None = None
        self._heading_parts: list[str] = []

        self._block_stack: list[tuple[str, list[str]]] = []

        # Collect events separately for inside-<article> and all-body so that
        # when an <article> element exists and has content, navigation/chrome
        # outside <article> is excluded cleanly.
        self._all_events: list[tuple[str, int | str]] = []
        self._article_events: list[tuple[str, int | str]] = []

    def _record_event(self, kind: str, payload: int | str) -> None:
        self._all_events.append((kind, payload))
        if self._article_depth > 0:
            self._article_events.append((kind, payload))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if lower == "title":
            self._in_title = True
            self._title_parts = []
            return

        if lower == "link":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            rel_tokens = {tok.lower() for tok in attr_map.get("rel", "").split()}
            href = attr_map.get("href", "").strip()
            if "canonical" in rel_tokens and href and self.canonical_url is None:
                self.canonical_url = href
            return

        if lower == "article":
            self.has_article = True
            self._article_depth += 1
            return

        if lower == "br":
            if self._block_stack:
                self._block_stack[-1][1].append(" ")
            elif self._active_heading_level is not None:
                self._heading_parts.append(" ")
            return

        if lower in self._HEADING_TAGS:
            self._active_heading_level = int(lower[1])
            self._heading_parts = []
            return

        if lower in self._BLOCK_TAGS:
            self._block_stack.append((lower, []))

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if lower == "title" and self._in_title:
            self._in_title = False
            candidate = _collapse_ws("".join(self._title_parts))
            if candidate and self.title is None:
                self.title = candidate
            self._title_parts = []
            return

        if lower == "article":
            self._article_depth = max(0, self._article_depth - 1)
            return

        if lower in self._HEADING_TAGS and self._active_heading_level == int(lower[1]):
            level = self._active_heading_level
            heading_text = _collapse_ws("".join(self._heading_parts))
            self._active_heading_level = None
            self._heading_parts = []
            if heading_text:
                if level == 1 and self.first_h1 is None:
                    self.first_h1 = heading_text
                self._record_event(f"h{level}", heading_text)
            return

        if lower in self._BLOCK_TAGS and self._block_stack:
            for idx in range(len(self._block_stack) - 1, -1, -1):
                if self._block_stack[idx][0] == lower:
                    _, parts = self._block_stack.pop(idx)
                    text = _collapse_ws("".join(parts))
                    if text:
                        self._record_event("paragraph", text)
                    break

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._active_heading_level is not None:
            self._heading_parts.append(data)
            return
        if self._block_stack:
            self._block_stack[-1][1].append(data)

    def select_events(self) -> list[tuple[str, int | str]]:
        if self.has_article and any(kind == "paragraph" for kind, _ in self._article_events):
            return self._article_events
        return self._all_events


def parse_html_source(
    html_text: str,
    *,
    document_name: str,
    path: str | PathLike[str] | None = None,
    source_id: str | None = None,
    title: str | None = None,
    canonical_url: str | None = None,
) -> SourceDocument:
    """Parse saved HTML text into a normalized ``SourceDocument``."""
    if not isinstance(html_text, str):
        raise SourceExtractionError("HTML content must be a string")

    parser = _SavedHtmlParser()
    parser.feed(html_text)
    parser.close()

    resolved_canonical = (
        canonical_url.strip()
        if isinstance(canonical_url, str) and canonical_url.strip()
        else parser.canonical_url
    )
    resolved_title = (
        title.strip()
        if isinstance(title, str) and title.strip()
        else (parser.title or parser.first_h1 or Path(document_name).stem or document_name)
    )
    resolved_source_id = build_source_id(
        SOURCE_TYPE_HTML,
        path=path,
        canonical_url=resolved_canonical,
        source_id=source_id,
    )

    events = parser.select_events()
    heading_stack: list[tuple[int, str]] = []
    paragraph_index = 0
    blocks: list[TextBlock] = []

    for kind, payload in events:
        text = str(payload)
        if kind.startswith("h"):
            level = int(kind[1:])
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            paragraph_index = 0
            continue

        if kind == "paragraph":
            paragraph_index += 1
            # Omit top-level <h1> from section path when it duplicates the article title.
            section_path = [
                heading_text
                for level, heading_text in heading_stack
                if not (level == 1 and heading_text.casefold() == resolved_title.casefold())
            ]
            section = section_path[-1] if section_path else None
            location: HtmlLocation = {
                "kind": "html",
                "section": section,
                "paragraph_index": paragraph_index,
                "section_path": section_path,
            }
            block_index = len(blocks)
            block: TextBlock = {
                "block_id": f"{resolved_source_id}:b{block_index}",
                "block_index": block_index,
                "source_id": resolved_source_id,
                "source_type": SOURCE_TYPE_HTML,
                "title": resolved_title,
                "text": text,
                "location": location,
            }
            if resolved_canonical is not None:
                block["canonical_url"] = resolved_canonical
            blocks.append(block)

    doc: SourceDocument = {
        "source_id": resolved_source_id,
        "source_type": SOURCE_TYPE_HTML,
        "title": resolved_title,
        "document_name": document_name,
        "blocks": blocks,
    }
    if resolved_canonical is not None:
        doc["canonical_url"] = resolved_canonical
    return doc


def extract_html_source(
    html_path: str | PathLike[str],
    *,
    source_id: str | None = None,
    title: str | None = None,
    canonical_url: str | None = None,
) -> SourceDocument:
    """Load and parse a local saved HTML article (``.html`` / ``.htm``)."""
    path = Path(html_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"HTML file not found: {path}")
    if not path.is_file():
        raise SourceExtractionError(f"HTML path is not a file: {path}")
    if path.suffix.lower() not in (".html", ".htm"):
        raise SourceExtractionError(f"File is not an HTML document: {path}")

    try:
        raw_html = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise SourceExtractionError(f"Unable to read HTML '{path}': {exc}") from exc

    return parse_html_source(
        raw_html,
        document_name=path.name,
        path=path,
        source_id=source_id,
        title=title,
        canonical_url=canonical_url,
    )


# ---------------------------------------------------------------------------
# Timed SRT Transcript Adapter
# ---------------------------------------------------------------------------


def _parse_srt_time_parts(hours: str, minutes: str, seconds: str, millis: str) -> int:
    h, m, s, ms = int(hours), int(minutes), int(seconds), int(millis)
    if not (0 <= m <= 59 and 0 <= s <= 59 and 0 <= ms <= 999):
        raise SourceExtractionError(
            f"Invalid SRT timestamp component: {hours}:{minutes}:{seconds},{millis}"
        )
    return ((h * 3600) + (m * 60) + s) * 1000 + ms


def _extract_speaker(text: str) -> str | None:
    match = _SRT_SPEAKER_RE.match(text)
    if match is None:
        return None
    speaker = match.group("speaker").strip()
    if speaker.lower() in _NON_SPEAKER_PREFIXES:
        return None
    return speaker


def parse_srt_source(
    srt_text: str,
    *,
    document_name: str,
    path: str | PathLike[str] | None = None,
    source_id: str | None = None,
    title: str | None = None,
) -> SourceDocument:
    """Parse timed SRT subtitle text into a normalized ``SourceDocument``.

    Validates every cue before returning so malformed timestamps or ranges fail
    atomically without producing partial source blocks.
    """
    if not isinstance(srt_text, str):
        raise SourceExtractionError("SRT content must be a string")

    resolved_title = (
        title.strip()
        if isinstance(title, str) and title.strip()
        else (Path(document_name).stem or document_name)
    )
    resolved_source_id = build_source_id(
        SOURCE_TYPE_SRT,
        path=path,
        source_id=source_id,
    )

    normalized = srt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return {
            "source_id": resolved_source_id,
            "source_type": SOURCE_TYPE_SRT,
            "title": resolved_title,
            "document_name": document_name,
            "blocks": [],
        }

    raw_cues = re.split(r"\n[ \t]*\n+", normalized)
    blocks: list[TextBlock] = []
    seen_cue_indices: set[int] = set()

    for block_position, raw_cue in enumerate(raw_cues, start=1):
        lines = [line.strip() for line in raw_cue.split("\n") if line.strip()]
        if len(lines) < 3:
            raise SourceExtractionError(
                f"Malformed SRT cue at block {block_position}: expected cue number, "
                "timestamp range, and caption text"
            )

        index_line = lines[0]
        if not index_line.isdigit() or int(index_line) < 1:
            raise SourceExtractionError(
                f"Invalid SRT cue number {index_line!r} at block {block_position}"
            )
        cue_index = int(index_line)
        if cue_index in seen_cue_indices:
            raise SourceExtractionError(f"Duplicate SRT cue number {cue_index}")
        seen_cue_indices.add(cue_index)

        time_line = lines[1]
        match = _SRT_TIMESTAMP_LINE_RE.match(time_line)
        if match is None:
            raise SourceExtractionError(
                f"Invalid SRT timestamp line in cue {cue_index}: {time_line!r}"
            )

        start_ms = _parse_srt_time_parts(
            match.group("sh"), match.group("sm"), match.group("ss"), match.group("sms")
        )
        end_ms = _parse_srt_time_parts(
            match.group("eh"), match.group("em"), match.group("es"), match.group("ems")
        )
        if end_ms <= start_ms:
            raise SourceExtractionError(
                f"Invalid SRT timestamp range in cue {cue_index}: "
                f"{time_line!r} (end timestamp must be after start timestamp)"
            )

        cue_text = _collapse_ws(" ".join(lines[2:]))
        if not cue_text:
            raise SourceExtractionError(f"Empty caption text in SRT cue {cue_index}")

        speaker = _extract_speaker(cue_text)
        location: SrtLocation = {
            "kind": "srt",
            "cue_index": cue_index,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "start_timestamp": format_timestamp_ms(start_ms),
            "end_timestamp": format_timestamp_ms(end_ms),
        }
        if speaker is not None:
            location["speaker"] = speaker

        block_index = len(blocks)
        blocks.append(
            {
                "block_id": f"{resolved_source_id}:b{block_index}",
                "block_index": block_index,
                "source_id": resolved_source_id,
                "source_type": SOURCE_TYPE_SRT,
                "title": resolved_title,
                "text": cue_text,
                "location": location,
            }
        )

    return {
        "source_id": resolved_source_id,
        "source_type": SOURCE_TYPE_SRT,
        "title": resolved_title,
        "document_name": document_name,
        "blocks": blocks,
    }


def extract_srt_source(
    srt_path: str | PathLike[str],
    *,
    source_id: str | None = None,
    title: str | None = None,
) -> SourceDocument:
    """Load and parse a local timed SRT transcript (``.srt``)."""
    path = Path(srt_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"SRT file not found: {path}")
    if not path.is_file():
        raise SourceExtractionError(f"SRT path is not a file: {path}")
    if path.suffix.lower() != ".srt":
        raise SourceExtractionError(f"File is not an SRT transcript: {path}")

    try:
        raw_srt = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise SourceExtractionError(f"Unable to read SRT '{path}': {exc}") from exc

    return parse_srt_source(
        raw_srt,
        document_name=path.name,
        path=path,
        source_id=source_id,
        title=title,
    )
