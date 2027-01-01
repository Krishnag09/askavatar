"""Streamlit human evaluation interface for AskAvatar's LLM-as-a-Judge pipeline.

Loads the strictly configuration-blind 60-item review sample
(``storage/eval/human_review_sample_blind.json``), never opens or references the
hidden LLM answer key, persists every saved human judgment atomically to a
separate annotation file (preserving the original blind dataset), and prevents
final Human-vs-LLM comparison export until all 60 items have been reviewed.

Launch locally with:
    uv run streamlit run app/human_review.py
"""

from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from typing import Any

# Ensure absolute ``app.*`` imports resolve when launched via ``streamlit run app/human_review.py``.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.eval_v2 import (
    DEFAULT_V2_BLIND_PATH,
    DEFAULT_V2_HUMAN_COMPLETED_PATH,
    DEFAULT_V2_HUMAN_PROGRESS_PATH,
    V2_SCORE_DEFINITIONS,
    compute_v2_review_summary,
    export_v2_completed_review,
    filtered_v2_item_indices,
    find_v2_resume_index,
    load_or_init_v2_review_session,
    record_v2_human_judgment,
)
from app.llm_judge import parse_evidence_claim

DEFAULT_EVAL_DIR = _PROJECT_ROOT / "storage" / "eval"
DEFAULT_BLIND_SAMPLE_PATH = DEFAULT_EVAL_DIR / "human_review_sample_blind.json"
DEFAULT_PROGRESS_PATH = DEFAULT_EVAL_DIR / "human_review_annotations.json"
DEFAULT_COMPLETED_PATH = DEFAULT_EVAL_DIR / "human_review_completed.json"

REVIEW_STATUS_UNREVIEWED = "unreviewed"
REVIEW_STATUS_REVIEWED = "reviewed"

DOCUMENT_DISPLAY_NAMES: dict[str, str] = {
    "manual": "Recovery Manual",
    "nist": "NIST Cybersecurity Framework 2.0",
}

# Fields that must NEVER appear in the blind review interface to preserve strict
# configuration blindness and independence from LLM-as-a-Judge predictions.
FORBIDDEN_BLIND_FIELDS: frozenset[str] = frozenset(
    {
        "llm_supported_labels",
        "llm_supporting_quotes",
        "llm_relevance",
        "llm_reasoning",
        "supported_labels",
        "contextual_summary",
        "embedding_text",
        "distance",
        "similarity",
        "score",
        "rank",
        "config",
        "collection",
    }
)


# ---------------------------------------------------------------------------
# 1. Pure Blindness, Relevance, Persistence, and Export Logic (UI-Independent)
# ---------------------------------------------------------------------------


def format_document_name(doc_code: str) -> str:
    """Return a clean human-readable document name for a benchmark document code."""
    return DOCUMENT_DISPLAY_NAMES.get(doc_code, doc_code)


def format_evidence_claim(raw_claim: str) -> str:
    """Strip PDF page numbers or NIST section markers so grading stays purely semantic."""
    return parse_evidence_claim(raw_claim)


_PURE_UNDERSCORE_LINE_RE = re.compile(r"^[ \t]*_{3,}[ \t]*$")
_TRAILING_UNDERSCORES_RE = re.compile(r"[ \t]*_{3,}[ \t]*$")
_INLINE_UNDERSCORES_RE = re.compile(r"[ \t]*_{3,}[ \t]*")
_EXCESSIVE_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MARKDOWN_ESCAPE_RE = re.compile(r"([\\`*_{}\[\]<>#+\-!|~$])")
_ORDERED_LIST_LINE_RE = re.compile(r"^(\s*\d+)\.", re.MULTILINE)


def format_passage_for_display(raw_text: str) -> str:
    """Format a retrieved passage for clean reading without altering source meaning.

    Display-only cleanup:
    - Removes decorative worksheet underscore lines and inline fill-in-the-blank underscores.
    - Trims trailing horizontal whitespace and collapses excessive blank lines.
    - Preserves all source words, paragraph breaks, headings, and lists verbatim.
    - Never truncates, summarizes, or rewrites source text.
    """
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.rstrip(" \t")
        if _PURE_UNDERSCORE_LINE_RE.fullmatch(stripped):
            cleaned_lines.append("")
            continue
        stripped = _TRAILING_UNDERSCORES_RE.sub("", stripped)
        stripped = _INLINE_UNDERSCORES_RE.sub(" ", stripped)
        cleaned_lines.append(stripped.rstrip(" \t"))

    result = "\n".join(cleaned_lines)
    result = _EXCESSIVE_BLANK_LINES_RE.sub("\n\n", result)
    return result.strip("\n")


def _escape_passage_markdown(display_text: str) -> str:
    """Escape Markdown syntax so source text renders cleanly without accidental formatting."""
    escaped = _MARKDOWN_ESCAPE_RE.sub(r"\\\1", display_text)
    escaped = _ORDERED_LIST_LINE_RE.sub(r"\1\\.", escaped)
    paragraphs = escaped.split("\n\n")
    return "\n\n".join("  \n".join(paragraph.split("\n")) for paragraph in paragraphs)


def derive_relevance(
    selected_labels: list[str] | set[str],
    valid_labels: list[str] | set[str],
) -> str:
    """Automatically derive ``full``, ``partial``, or ``none`` from selected evidence labels.

    - ``full``: all expected evidence labels are supported.
    - ``partial``: some (at least one, but not all) expected evidence labels are supported.
    - ``none``: no expected evidence labels are supported.
    """
    valid_set = set(valid_labels)
    if not valid_set:
        raise ValueError("Expected evidence labels must be non-empty for positive review items")
    selected_set = set(selected_labels)
    unknown = selected_set - valid_set
    if unknown:
        raise ValueError(
            f"Unknown evidence label(s) {sorted(unknown)} (valid: {sorted(valid_set)})"
        )
    if not selected_set:
        return "none"
    if selected_set == valid_set:
        return "full"
    return "partial"


def assert_strictly_blind_dataset(dataset: dict[str, Any]) -> None:
    """Reject any dataset containing LLM predictions, scores, ranks, or config metadata."""
    if not isinstance(dataset, dict):
        raise ValueError("Blind review dataset must be a JSON object with an 'items' list")
    if "judgments" in dataset:
        raise ValueError("Refusing to load LLM answer key file into the blind human review UI")
    if not isinstance(dataset.get("items"), list):
        raise ValueError("Blind review dataset must be a JSON object with an 'items' list")

    for item in dataset["items"]:
        if not isinstance(item, dict):
            raise ValueError("Each blind review item must be a JSON object")
        leaked = FORBIDDEN_BLIND_FIELDS.intersection(item.keys())
        if leaked:
            raise ValueError(
                f"Blindness violation on {item.get('review_id')!r}: "
                f"forbidden field(s) present: {sorted(leaked)}"
            )


def load_blind_sample(blind_path: Path = DEFAULT_BLIND_SAMPLE_PATH) -> dict[str, Any]:
    """Load and validate the original blind human review sheet without modifying it."""
    resolved = blind_path.expanduser()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Blind human review dataset not found at {resolved}. "
            "Run `uv run python -m app.llm_judge sample-human` first."
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    assert_strictly_blind_dataset(data)
    return data


def _initialize_item_state(raw_item: dict[str, Any]) -> dict[str, Any]:
    """Build a normalized item record distinguishing unreviewed from irrelevant items."""
    item = copy.deepcopy(raw_item)
    status = item.get("review_status")
    existing_rel = str(item.get("human_relevance", "")).strip()
    existing_labels = sorted(set(item.get("human_supported_labels") or []))

    if status not in (REVIEW_STATUS_UNREVIEWED, REVIEW_STATUS_REVIEWED):
        # Infer reviewed state only when an explicit relevance label was already saved.
        status = REVIEW_STATUS_REVIEWED if existing_rel in ("full", "partial", "none") else REVIEW_STATUS_UNREVIEWED

    if status == REVIEW_STATUS_UNREVIEWED:
        item["review_status"] = REVIEW_STATUS_UNREVIEWED
        item["human_supported_labels"] = []
        item["human_relevance"] = ""
        item["human_no_supporting_evidence"] = False
        item["human_uncertain"] = bool(item.get("human_uncertain", False))
        item["human_notes"] = str(item.get("human_notes") or "")
        item["reviewed_at"] = None
    else:
        valid_labels = set(item["evidence"].keys())
        derived = derive_relevance(existing_labels, valid_labels)
        if existing_rel and existing_rel != derived:
            raise ValueError(
                f"Corrupted progress on {item['review_id']}: "
                f"labels={existing_labels} implies {derived!r}, found {existing_rel!r}"
            )
        item["review_status"] = REVIEW_STATUS_REVIEWED
        item["human_supported_labels"] = existing_labels
        item["human_relevance"] = derived
        item["human_no_supporting_evidence"] = len(existing_labels) == 0
        item["human_uncertain"] = bool(item.get("human_uncertain", False))
        item["human_notes"] = str(item.get("human_notes") or "")
        item["reviewed_at"] = item.get("reviewed_at")
    return item


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` via same-directory temp file + fsync + replace."""
    resolved = path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_or_init_review_session(
    blind_path: Path = DEFAULT_BLIND_SAMPLE_PATH,
    progress_path: Path = DEFAULT_PROGRESS_PATH,
) -> dict[str, Any]:
    """Load an interrupted review session from ``progress_path`` or initialize from ``blind_path``.

    The original blind dataset at ``blind_path`` is always treated as immutable source data.
    When resuming from ``progress_path``, every saved review state is verified against the
    canonical ``review_id`` and expected evidence labels from ``blind_path``.
    """
    blind_data = load_blind_sample(blind_path)
    resolved_progress = progress_path.expanduser()

    saved_by_id: dict[str, dict[str, Any]] = {}
    if resolved_progress.exists():
        saved_data = json.loads(resolved_progress.read_text(encoding="utf-8"))
        assert_strictly_blind_dataset(saved_data)
        saved_by_id = {item["review_id"]: item for item in saved_data["items"]}

    merged_items: list[dict[str, Any]] = []
    for base_item in blind_data["items"]:
        rid = base_item["review_id"]
        merged = copy.deepcopy(base_item)
        if rid in saved_by_id:
            saved_item = saved_by_id[rid]
            if saved_item.get("chunk_id") != base_item["chunk_id"]:
                raise ValueError(
                    f"Progress file mismatch on {rid}: chunk_id does not match blind dataset"
                )
            for field in (
                "review_status",
                "human_supported_labels",
                "human_relevance",
                "human_no_supporting_evidence",
                "human_uncertain",
                "human_notes",
                "reviewed_at",
            ):
                if field in saved_item:
                    merged[field] = saved_item[field]
        merged_items.append(_initialize_item_state(merged))

    session = copy.deepcopy(blind_data)
    session["source_blind_file"] = str(blind_path.expanduser())
    session["items"] = merged_items
    session["review_progress"] = compute_review_summary(session)
    return session


def compute_review_summary(session: dict[str, Any]) -> dict[str, Any]:
    """Compute live review counts, relevance breakdown, and completion status."""
    items = session["items"]
    total = len(items)
    reviewed = 0
    unreviewed_indices: list[int] = []
    uncertain_indices: list[int] = []
    by_relevance = {"full": 0, "partial": 0, "none": 0}

    for idx, item in enumerate(items):
        if item.get("human_uncertain"):
            uncertain_indices.append(idx)
        if item.get("review_status") == REVIEW_STATUS_REVIEWED:
            reviewed += 1
            rel = item.get("human_relevance")
            if rel in by_relevance:
                by_relevance[rel] += 1
        else:
            unreviewed_indices.append(idx)

    return {
        "total": total,
        "reviewed": reviewed,
        "unreviewed": total - reviewed,
        "uncertain": len(uncertain_indices),
        "by_relevance": by_relevance,
        "is_complete": total > 0 and reviewed == total,
        "unreviewed_indices": unreviewed_indices,
        "uncertain_indices": uncertain_indices,
    }


def record_human_judgment(
    session: dict[str, Any],
    *,
    review_id: str,
    selected_labels: list[str],
    no_supporting_evidence: bool,
    uncertain: bool = False,
    notes: str = "",
    progress_path: Path | None = None,
    completed_path: Path | None = None,
) -> dict[str, Any]:
    """Validate, record, and atomically persist a reviewer judgment for one item.

    Enforces explicit human intent:
    - Either at least one expected evidence label is selected, OR
      ``no_supporting_evidence=True`` is explicitly chosen (mutually exclusive).
    - Automatically derives ``human_relevance`` (``full``, ``partial``, or ``none``).
    - Atomically saves live progress to ``progress_path``.
    - Only writes ``completed_path`` once 100% of items in the session are reviewed.
    """
    target_item: dict[str, Any] | None = None
    for item in session["items"]:
        if item["review_id"] == review_id:
            target_item = item
            break
    if target_item is None:
        raise ValueError(f"Unknown review_id {review_id!r}")

    normalized_labels = sorted(set(selected_labels))
    if no_supporting_evidence and normalized_labels:
        raise ValueError(
            "Cannot select both supporting evidence claims and 'No supporting evidence'"
        )
    if not no_supporting_evidence and not normalized_labels:
        raise ValueError(
            "Select at least one supported evidence claim or check 'No supporting evidence'"
        )

    valid_labels = set(target_item["evidence"].keys())
    derived_relevance = derive_relevance(normalized_labels, valid_labels)

    target_item["review_status"] = REVIEW_STATUS_REVIEWED
    target_item["human_supported_labels"] = normalized_labels
    target_item["human_relevance"] = derived_relevance
    target_item["human_no_supporting_evidence"] = bool(no_supporting_evidence)
    target_item["human_uncertain"] = bool(uncertain)
    target_item["human_notes"] = notes.strip()
    target_item["reviewed_at"] = datetime.now(UTC).isoformat()

    summary = compute_review_summary(session)
    session["review_progress"] = summary
    session["updated_at"] = target_item["reviewed_at"]

    if progress_path is not None:
        write_json_atomic(progress_path, session)
    if completed_path is not None and summary["is_complete"]:
        export_completed_review(session, completed_path)

    return target_item


def validate_ready_for_comparison(session: dict[str, Any]) -> None:
    """Verify every item is explicitly reviewed with valid derived relevance before comparison."""
    assert_strictly_blind_dataset(session)
    items = session["items"]
    if not items:
        raise ValueError("Review session contains no items")

    unreviewed_ids: list[str] = []
    for item in items:
        rid = item["review_id"]
        if item.get("review_status") != REVIEW_STATUS_REVIEWED:
            unreviewed_ids.append(rid)
            continue
        valid_labels = set(item["evidence"].keys())
        labels = sorted(set(item.get("human_supported_labels") or []))
        expected_rel = derive_relevance(labels, valid_labels)
        actual_rel = str(item.get("human_relevance", "")).strip()
        if actual_rel != expected_rel:
            raise ValueError(
                f"Inconsistent human judgment on {rid}: labels={labels} "
                f"implies {expected_rel!r}, got {actual_rel!r}"
            )
        if not labels and not item.get("human_no_supporting_evidence", False):
            raise ValueError(
                f"Item {rid} has empty labels without explicit 'No supporting evidence' confirmation"
            )

    if unreviewed_ids:
        preview = ", ".join(unreviewed_ids[:5])
        suffix = "..." if len(unreviewed_ids) > 5 else ""
        raise ValueError(
            f"Final comparison is blocked: {len(unreviewed_ids)} of {len(items)} "
            f"item(s) remain unreviewed ({preview}{suffix})."
        )


def export_completed_review(
    session: dict[str, Any],
    output_path: Path = DEFAULT_COMPLETED_PATH,
) -> dict[str, Any]:
    """Export a validated, 100%-complete human review JSON compatible with ``app.llm_judge compare``."""
    validate_ready_for_comparison(session)

    export_payload = copy.deepcopy(session)
    export_payload["completed_at"] = datetime.now(UTC).isoformat()
    export_payload["review_progress"] = compute_review_summary(session)
    write_json_atomic(output_path, export_payload)
    return export_payload


def find_resume_index(session: dict[str, Any]) -> int:
    """Return the first unreviewed item index for resuming, or 0 if all items are reviewed."""
    summary = compute_review_summary(session)
    if summary["unreviewed_indices"]:
        return summary["unreviewed_indices"][0]
    return 0


def filtered_item_indices(session: dict[str, Any], filter_mode: str) -> list[int]:
    """Return item indices matching ``all``, ``unreviewed``, or ``uncertain`` filter."""
    items = session["items"]
    if filter_mode == "unreviewed":
        return [
            idx
            for idx, item in enumerate(items)
            if item.get("review_status") != REVIEW_STATUS_REVIEWED
        ]
    if filter_mode == "uncertain":
        return [idx for idx, item in enumerate(items) if item.get("human_uncertain")]
    return list(range(len(items)))


def step_index(indices: list[int], current_index: int, delta: int) -> int:
    """Move forward (+1) or backward (-1) within ``indices`` safely clamped to bounds."""
    if not indices:
        return current_index
    if current_index in indices:
        pos = indices.index(current_index)
        next_pos = max(0, min(len(indices) - 1, pos + delta))
        return indices[next_pos]
    # Current item fell out of the active filter (e.g. just reviewed under 'unreviewed'):
    # move to the nearest item after (or before) current_index.
    if delta >= 0:
        for idx in indices:
            if idx > current_index:
                return idx
        return indices[0]
    for idx in reversed(indices):
        if idx < current_index:
            return idx
    return indices[-1]


# ---------------------------------------------------------------------------
# 2. Streamlit Local Review Interface
# ---------------------------------------------------------------------------

ANNOTATION_INSTRUCTIONS = (
    "Select every evidence claim substantively supported by the passage above, "
    "or select **None of the above**. Judge strictly from the passage text. "
    "Do not credit standalone headings, table-of-contents lines, or topical "
    "similarity without substantive support."
)


def _sync_widget_state_for_item(st: Any, item: dict[str, Any]) -> None:
    """Restore per-item Streamlit widget state from the saved item whenever navigating to it."""
    rid = item["review_id"]
    evidence_keys = sorted(item["evidence"].keys())
    required_keys = [*(f"ev_{rid}_{label}" for label in evidence_keys), f"none_{rid}", f"unc_{rid}", f"notes_{rid}"]

    if st.session_state.get("_active_review_id") == rid and all(
        key in st.session_state for key in required_keys
    ):
        return

    saved_labels = set(item.get("human_supported_labels") or [])
    for label in evidence_keys:
        st.session_state[f"ev_{rid}_{label}"] = label in saved_labels
    st.session_state[f"none_{rid}"] = bool(item.get("human_no_supporting_evidence", False))
    st.session_state[f"unc_{rid}"] = bool(item.get("human_uncertain", False))
    st.session_state[f"notes_{rid}"] = str(item.get("human_notes") or "")
    st.session_state["_active_review_id"] = rid


def _display_path(path: Path) -> str:
    """Display ``path`` relative to project root when inside it, else as a full path."""
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(_PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _format_item_option(idx: int, item: dict[str, Any]) -> str:
    """Format a compact jump-menu label without revealing derived relevance."""
    status = item.get("review_status")
    badge = "Reviewed" if status == REVIEW_STATUS_REVIEWED else "Unreviewed"
    if item.get("human_uncertain"):
        badge += " · Flagged"
    doc_short = "Manual" if item.get("doc") == "manual" else "NIST"
    return f"#{idx + 1:02d} ({doc_short}) — {badge}"


def _render_v1_interface(
    st: Any,
    *,
    blind_path: Path = DEFAULT_BLIND_SAMPLE_PATH,
    progress_path: Path = DEFAULT_PROGRESS_PATH,
    completed_path: Path = DEFAULT_COMPLETED_PATH,
) -> None:
    """Render the V1 binary evidence review interface (without calling set_page_config)."""
    if "review_session" not in st.session_state:
        st.session_state["review_session"] = load_or_init_review_session(
            blind_path=blind_path,
            progress_path=progress_path,
        )
        st.session_state["current_index"] = find_resume_index(st.session_state["review_session"])
        st.session_state["filter_mode"] = "all"
        st.session_state["flash_message"] = None
        st.session_state["toast_message"] = None
        st.session_state["_active_review_id"] = None

    session: dict[str, Any] = st.session_state["review_session"]
    items: list[dict[str, Any]] = session["items"]
    total_items = len(items)
    summary = compute_review_summary(session)

    # Sidebar: Queue navigation, filters, and completion/comparison gate.
    with st.sidebar:
        st.subheader("Review queue", icon=":material/fact_check:")
        st.caption("Blind to model, rank, score, config, and LLM judge.")

        st.progress(
            summary["reviewed"] / total_items if total_items else 0.0,
            text=f"Reviewed: {summary['reviewed']} / {total_items}",
        )
        col_a, col_b = st.columns(2)
        col_a.metric("Remaining", summary["unreviewed"], height="stretch")
        col_b.metric("Flagged", summary["uncertain"], height="stretch")

        filter_labels = {
            "all": f"All items ({total_items})",
            "unreviewed": f"Unreviewed only ({summary['unreviewed']})",
            "uncertain": f"Flagged for review ({summary['uncertain']})",
        }
        chosen_filter = st.radio(
            "Queue filter",
            options=["all", "unreviewed", "uncertain"],
            format_func=lambda key: filter_labels[key],
            key="filter_mode",
        )

        visible_indices = filtered_item_indices(session, chosen_filter)
        current_idx = int(st.session_state["current_index"])
        if visible_indices and current_idx not in visible_indices:
            current_idx = visible_indices[0]
            st.session_state["current_index"] = current_idx

        if visible_indices:
            st.session_state["jump_to_item"] = current_idx

            def _on_jump_changed() -> None:
                st.session_state["current_index"] = int(st.session_state["jump_to_item"])

            st.selectbox(
                "Jump to item",
                options=visible_indices,
                format_func=lambda i: _format_item_option(i, items[i]),
                key="jump_to_item",
                on_change=_on_jump_changed,
            )

        st.subheader("Final comparison gate")
        if summary["is_complete"]:
            st.success(f"All {total_items} of {total_items} items reviewed.")
            if st.button(
                "Export / refresh final file",
                icon=":material/download:",
                width="stretch",
                key="sidebar_export_complete",
            ):
                export_completed_review(session, completed_path)
                st.session_state["flash_message"] = (
                    "success",
                    f"Exported completed review to {completed_path.name}.",
                )
                st.rerun()
            st.caption("Run comparison against the hidden LLM answer key:")
            st.code(
                "uv run python -m app.llm_judge compare "
                f"--human-file {_display_path(completed_path)} --overwrite",
                language="bash",
            )
        else:
            st.warning(
                f"Comparison locked until all {total_items} items are reviewed "
                f"({summary['unreviewed']} remaining)."
            )
            st.button(
                "Export final comparison file",
                icon=":material/lock:",
                disabled=True,
                width="stretch",
                key="sidebar_export_locked",
                help=f"Finish reviewing all {total_items} items to unlock final comparison.",
            )

        st.caption(f"Live progress: `{_display_path(progress_path)}`")
        st.caption(f"Original blind file (read-only): `{blind_path.name}`")

    # Main content area.
    if not visible_indices:
        st.info(
            "No items match the current sidebar filter. "
            "Open the sidebar and switch back to **All items** to review or edit any judgment."
        )
        return

    current_idx = int(st.session_state["current_index"])
    item = items[current_idx]
    rid = item["review_id"]
    _sync_widget_state_for_item(st, item)

    toast_msg = st.session_state.pop("toast_message", None)
    if toast_msg:
        st.toast(toast_msg, icon=":material/check_circle:")

    flash = st.session_state.pop("flash_message", None)
    if flash is not None:
        level, msg = flash
        getattr(st, level)(msg)

    # 1. Compact header: Document name | Item X of N | Progress bar
    header_doc, header_item, header_progress = st.columns(
        [2.5, 1.5, 2.0],
        vertical_alignment="center",
    )
    with header_doc:
        st.markdown(f"**{format_document_name(item['doc'])}**")
    with header_item:
        item_label = f"Item {current_idx + 1} of {total_items}"
        if item["review_status"] == REVIEW_STATUS_REVIEWED:
            item_label += " · Saved"
        st.markdown(item_label, text_alignment="center")
    with header_progress:
        st.progress(
            summary["reviewed"] / total_items if total_items else 0.0,
            text=f"{summary['reviewed']} of {total_items} reviewed",
        )

    # 2. Question
    with st.container(gap=None):
        st.caption("Question")
        st.markdown(f"##### {item['question']}")

    # 3. Retrieved passage (display-cleaned, complete, with expandable original text)
    display_passage = format_passage_for_display(item["text"])
    passage_height: int | str = 280 if len(display_passage.splitlines()) > 15 else "content"
    with st.container(border=True, height=passage_height):
        st.markdown(_escape_passage_markdown(display_passage))

    with st.expander("View original text", expanded=False):
        st.text(item["text"])

    # 4. Evidence selection (no derived relevance shown during annotation)
    st.markdown("**What does this passage support?**", help=ANNOTATION_INSTRUCTIONS)

    evidence_keys = sorted(item["evidence"].keys())

    def _on_claim_toggled(changed_label: str) -> None:
        if st.session_state.get(f"ev_{rid}_{changed_label}"):
            st.session_state[f"none_{rid}"] = False

    def _on_none_toggled() -> None:
        if st.session_state.get(f"none_{rid}"):
            for lbl in evidence_keys:
                st.session_state[f"ev_{rid}_{lbl}"] = False

    selected_labels: list[str] = []
    with st.container(gap=None):
        for label in evidence_keys:
            claim_text = format_evidence_claim(item["evidence"][label])
            checked = st.checkbox(
                claim_text,
                key=f"ev_{rid}_{label}",
                on_change=_on_claim_toggled,
                args=(label,),
            )
            if checked:
                selected_labels.append(label)

        no_evidence_checked = st.checkbox(
            "None of the above",
            key=f"none_{rid}",
            on_change=_on_none_toggled,
        )

    # Optional reviewer comments (collapsed by default)
    with st.expander("Optional reviewer comments", expanded=False):
        notes_text = st.text_area(
            "Reviewer comments",
            key=f"notes_{rid}",
            placeholder="Add brief rationale, edge-case notes, or follow-up questions (optional)...",
            height=80,
            label_visibility="collapsed",
        )

    # 5. Navigation controls: [Previous]    [Flag for review]    [Save & Next]
    nav_prev, nav_flag, nav_save = st.columns([1, 1.3, 1.3], vertical_alignment="center")

    with nav_prev:
        prev_clicked = st.button(
            "Previous",
            icon=":material/arrow_back:",
            width="stretch",
            key="nav_prev",
            disabled=len(visible_indices) <= 1 or visible_indices.index(current_idx) == 0,
        )

    with nav_flag:
        with st.container(horizontal=True, horizontal_alignment="center"):
            uncertain_checked = st.checkbox(
                "Flag for review",
                key=f"unc_{rid}",
                wrap=True,
            )

    with nav_save:
        save_clicked = st.button(
            "Save & Next",
            icon=":material/arrow_forward:",
            icon_position="right",
            type="primary",
            width="stretch",
            key="nav_save",
        )

    if prev_clicked:
        st.session_state["current_index"] = step_index(visible_indices, current_idx, -1)
        st.rerun()

    if save_clicked:
        try:
            record_human_judgment(
                session,
                review_id=rid,
                selected_labels=selected_labels,
                no_supporting_evidence=no_evidence_checked,
                uncertain=uncertain_checked,
                notes=notes_text,
                progress_path=progress_path,
                completed_path=completed_path,
            )
        except ValueError as exc:
            error_msg = str(exc).replace("'No supporting evidence'", "'None of the above'")
            st.error(error_msg)
        else:
            updated_summary = compute_review_summary(session)
            next_visible = filtered_item_indices(session, chosen_filter)
            if updated_summary["is_complete"]:
                st.session_state["flash_message"] = (
                    "success",
                    f"All {total_items} of {total_items} items reviewed. "
                    f"Final comparison file written to {completed_path.name}.",
                )
            else:
                st.session_state["toast_message"] = (
                    f"Saved item {current_idx + 1} "
                    f"({updated_summary['reviewed']}/{total_items} reviewed)"
                )
            if next_visible:
                st.session_state["current_index"] = step_index(next_visible, current_idx, +1)
            st.rerun()


def render_app(
    blind_path: Path = DEFAULT_BLIND_SAMPLE_PATH,
    progress_path: Path = DEFAULT_PROGRESS_PATH,
    completed_path: Path = DEFAULT_COMPLETED_PATH,
) -> None:
    """Render the V1 local Streamlit blind human evaluation interface."""
    import streamlit as st

    st.set_page_config(
        page_title="AskAvatar evidence review",
        page_icon=":material/fact_check:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _render_v1_interface(
        st,
        blind_path=blind_path,
        progress_path=progress_path,
        completed_path=completed_path,
    )


# ---------------------------------------------------------------------------
# 3. V2 Graded-Relevance Pilot Review Interface
# ---------------------------------------------------------------------------

V2_ANNOTATION_INSTRUCTIONS = (
    "Rate passage-level support on the 3-tier scale using semantic meaning rather than "
    "exact keyword matching. Use the reference evidence criteria as guidance for a complete "
    "answer. Do not use external knowledge or infer missing passage content. Reject headings, "
    "table-of-contents entries, and mere topical background."
)


def _sync_v2_widget_state_for_item(st: Any, item: dict[str, Any]) -> None:
    """Restore per-item V2 Streamlit widget keys from the saved item whenever navigating to it."""
    rid = item["review_id"]
    required_keys = (f"v2_score_{rid}", f"v2_unc_{rid}", f"v2_notes_{rid}")
    if st.session_state.get("_v2_active_review_id") == rid and all(
        key in st.session_state for key in required_keys
    ):
        return

    st.session_state[f"v2_score_{rid}"] = item.get("human_score")
    st.session_state[f"v2_unc_{rid}"] = bool(item.get("human_uncertain", False))
    st.session_state[f"v2_notes_{rid}"] = str(item.get("human_notes") or "")
    st.session_state["_v2_active_review_id"] = rid


def _render_v2_interface(
    st: Any,
    *,
    blind_path: Path = DEFAULT_V2_BLIND_PATH,
    progress_path: Path = DEFAULT_V2_HUMAN_PROGRESS_PATH,
    completed_path: Path = DEFAULT_V2_HUMAN_COMPLETED_PATH,
) -> None:
    """Render the V2 graded-relevance blind review interface (without calling set_page_config)."""
    if "v2_review_session" not in st.session_state:
        try:
            st.session_state["v2_review_session"] = load_or_init_v2_review_session(
                blind_path=blind_path,
                progress_path=progress_path,
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
            return
        st.session_state["v2_current_index"] = find_v2_resume_index(
            st.session_state["v2_review_session"]
        )
        st.session_state["v2_filter_mode"] = "all"
        st.session_state["v2_flash_message"] = None
        st.session_state["v2_toast_message"] = None
        st.session_state["_v2_active_review_id"] = None

    session: dict[str, Any] = st.session_state["v2_review_session"]
    items: list[dict[str, Any]] = session["items"]
    total_items = len(items)
    summary = compute_v2_review_summary(session)

    # Sidebar: V2 progress, filters, jump selector, and completion/comparison gate.
    with st.sidebar:
        st.subheader("V2 graded review queue", icon=":material/fact_check:")
        st.caption(
            "Randomized presentation order. Blind to retrieval rank, score, config, and LLM judge."
        )

        st.progress(
            summary["reviewed"] / total_items if total_items else 0.0,
            text=f"Reviewed: {summary['reviewed']} / {total_items}",
        )
        col_a, col_b = st.columns(2)
        col_a.metric("Remaining", summary["unreviewed"], height="stretch")
        col_b.metric("Flagged", summary["uncertain"], height="stretch")

        filter_labels = {
            "all": f"All items ({total_items})",
            "unreviewed": f"Unreviewed only ({summary['unreviewed']})",
            "uncertain": f"Flagged for review ({summary['uncertain']})",
        }
        chosen_filter = st.radio(
            "V2 queue filter",
            options=["all", "unreviewed", "uncertain"],
            format_func=lambda key: filter_labels[key],
            key="v2_filter_mode",
        )

        visible_indices = filtered_v2_item_indices(session, chosen_filter)
        current_idx = int(st.session_state["v2_current_index"])
        if visible_indices and current_idx not in visible_indices:
            current_idx = visible_indices[0]
            st.session_state["v2_current_index"] = current_idx

        if visible_indices:
            st.session_state["v2_jump_to_item"] = current_idx

            def _on_v2_jump_changed() -> None:
                st.session_state["v2_current_index"] = int(st.session_state["v2_jump_to_item"])

            st.selectbox(
                "Jump to V2 item",
                options=visible_indices,
                format_func=lambda i: _format_item_option(i, items[i]),
                key="v2_jump_to_item",
                on_change=_on_v2_jump_changed,
            )

        st.subheader("V2 comparison gate")
        if summary["is_complete"]:
            st.success(f"All {total_items} of {total_items} items reviewed.")
            if st.button(
                "Export / refresh V2 final file",
                icon=":material/download:",
                width="stretch",
                key="v2_sidebar_export_complete",
            ):
                export_v2_completed_review(session, completed_path)
                st.session_state["v2_flash_message"] = (
                    "success",
                    f"Exported completed V2 review to {completed_path.name}.",
                )
                st.rerun()
            st.caption("Run V2 calibration comparison against hidden LLM judgments:")
            st.code(
                "uv run python -m app.eval_v2 compare "
                f"--human-file {_display_path(completed_path)} --overwrite",
                language="bash",
            )
        else:
            st.warning(
                f"Comparison locked until all {total_items} items are reviewed "
                f"({summary['unreviewed']} remaining)."
            )
            st.button(
                "Export V2 comparison file",
                icon=":material/lock:",
                disabled=True,
                width="stretch",
                key="v2_sidebar_export_locked",
                help=f"Finish reviewing all {total_items} items to unlock V2 comparison.",
            )

        st.caption(f"Live progress: `{_display_path(progress_path)}`")
        st.caption(f"Original blind file (read-only): `{blind_path.name}`")

    # Main content area.
    if not visible_indices:
        st.info(
            "No items match the current sidebar filter. "
            "Open the sidebar and switch back to **All items** to review or edit any rating."
        )
        return

    current_idx = int(st.session_state["v2_current_index"])
    item = items[current_idx]
    rid = item["review_id"]
    _sync_v2_widget_state_for_item(st, item)

    toast_msg = st.session_state.pop("v2_toast_message", None)
    if toast_msg:
        st.toast(toast_msg, icon=":material/check_circle:")

    flash = st.session_state.pop("v2_flash_message", None)
    if flash is not None:
        level, msg = flash
        getattr(st, level)(msg)

    # 1. Compact header: Document name | Item X of 30 | Progress bar
    header_doc, header_item, header_progress = st.columns(
        [2.5, 1.5, 2.0],
        vertical_alignment="center",
    )
    with header_doc:
        st.markdown(f"**{format_document_name(item['doc'])}** · V2 pilot")
    with header_item:
        item_label = f"Item {current_idx + 1} of {total_items}"
        if item["review_status"] == REVIEW_STATUS_REVIEWED:
            item_label += " · Saved"
        st.markdown(item_label, text_alignment="center")
    with header_progress:
        st.progress(
            summary["reviewed"] / total_items if total_items else 0.0,
            text=f"{summary['reviewed']} of {total_items} reviewed",
        )

    # 2. Question
    with st.container(gap=None):
        st.caption("Question")
        st.markdown(f"##### {item['question']}")

    # 3. Retrieved passage (display-cleaned, complete, with expandable original text)
    display_passage = format_passage_for_display(item["text"])
    passage_height: int | str = 280 if len(display_passage.splitlines()) > 15 else "content"
    with st.container(border=True, height=passage_height):
        st.markdown(_escape_passage_markdown(display_passage))

    with st.expander("View original text", expanded=False):
        st.text(item["text"])

    # 4. Reference evidence claims (read-only criteria)
    with st.container(gap=None):
        st.caption("Reference evidence criteria")
        for label in sorted(item["evidence"].keys()):
            st.markdown(f"- {format_evidence_claim(item['evidence'][label])}")

    # 5. Three mutually exclusive graded rating options (no preselection when unreviewed)
    st.markdown(
        "**How well does this passage support the question?**",
        help=V2_ANNOTATION_INSTRUCTIONS,
    )
    selected_score = st.radio(
        "Passage support rating",
        options=[2, 1, 0],
        format_func=lambda sc: f"{sc} — {V2_SCORE_DEFINITIONS[sc]['label']}",
        captions=[
            V2_SCORE_DEFINITIONS[2]["description"],
            V2_SCORE_DEFINITIONS[1]["description"],
            V2_SCORE_DEFINITIONS[0]["description"],
        ],
        key=f"v2_score_{rid}",
        label_visibility="collapsed",
    )

    # Optional reviewer comments (collapsed by default)
    with st.expander("Optional reviewer comments", expanded=False):
        notes_text = st.text_area(
            "Reviewer comments",
            key=f"v2_notes_{rid}",
            placeholder="Add brief rationale, edge-case notes, or follow-up questions (optional)...",
            height=80,
            label_visibility="collapsed",
        )

    # 6. Navigation controls: [Previous]    [Flag for review]    [Save & Next]
    nav_prev, nav_flag, nav_save = st.columns([1, 1.3, 1.3], vertical_alignment="center")

    with nav_prev:
        prev_clicked = st.button(
            "Previous",
            icon=":material/arrow_back:",
            width="stretch",
            key="v2_nav_prev",
            disabled=len(visible_indices) <= 1 or visible_indices.index(current_idx) == 0,
        )

    with nav_flag:
        with st.container(horizontal=True, horizontal_alignment="center"):
            uncertain_checked = st.checkbox(
                "Flag for review",
                key=f"v2_unc_{rid}",
                wrap=True,
            )

    with nav_save:
        save_clicked = st.button(
            "Save & Next",
            icon=":material/arrow_forward:",
            icon_position="right",
            type="primary",
            width="stretch",
            key="v2_nav_save",
        )

    if prev_clicked:
        st.session_state["v2_current_index"] = step_index(visible_indices, current_idx, -1)
        st.rerun()

    if save_clicked:
        try:
            record_v2_human_judgment(
                session,
                review_id=rid,
                score=selected_score,
                uncertain=uncertain_checked,
                notes=notes_text,
                progress_path=progress_path,
                completed_path=completed_path,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            updated_summary = compute_v2_review_summary(session)
            next_visible = filtered_v2_item_indices(session, chosen_filter)
            if updated_summary["is_complete"]:
                st.session_state["v2_flash_message"] = (
                    "success",
                    f"All {total_items} of {total_items} items reviewed. "
                    f"V2 comparison file written to {completed_path.name}.",
                )
            else:
                st.session_state["v2_toast_message"] = (
                    f"Saved item {current_idx + 1} "
                    f"({updated_summary['reviewed']}/{total_items} reviewed)"
                )
            if next_visible:
                st.session_state["v2_current_index"] = step_index(next_visible, current_idx, +1)
            st.rerun()


def render_v2_app(
    blind_path: Path = DEFAULT_V2_BLIND_PATH,
    progress_path: Path = DEFAULT_V2_HUMAN_PROGRESS_PATH,
    completed_path: Path = DEFAULT_V2_HUMAN_COMPLETED_PATH,
) -> None:
    """Render the V2 graded-relevance Streamlit blind human evaluation interface."""
    import streamlit as st

    st.set_page_config(
        page_title="AskAvatar V2 graded review",
        page_icon=":material/fact_check:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _render_v2_interface(
        st,
        blind_path=blind_path,
        progress_path=progress_path,
        completed_path=completed_path,
    )


def _parse_cli_mode(argv: list[str] | None = None) -> str:
    """Parse optional ``--mode v1|v2`` passed after ``streamlit run app/human_review.py --``."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=("v1", "v2"), default="v1")
    known, _ = parser.parse_known_args(argv)
    return str(known.mode)


def _run_cli_entrypoint() -> None:
    """Launch Streamlit review UI in V1 (default) or V2 mode with a sidebar mode switch."""
    import streamlit as st

    initial_mode = _parse_cli_mode()
    st.session_state.setdefault("review_mode", initial_mode)
    active_mode = st.session_state["review_mode"]

    st.set_page_config(
        page_title="AskAvatar V2 graded review" if active_mode == "v2" else "AskAvatar evidence review",
        page_icon=":material/fact_check:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    with st.sidebar:
        selected_mode = st.segmented_control(
            "Review mode",
            options=["v1", "v2"],
            format_func=lambda m: "V1 (Binary)" if m == "v1" else "V2 (Graded)",
            required=True,
            key="review_mode",
            width="stretch",
        )
        selected_mode = selected_mode or initial_mode

    if selected_mode == "v2":
        _render_v2_interface(st)
    else:
        _render_v1_interface(st)


if __name__ == "__main__":
    _run_cli_entrypoint()
