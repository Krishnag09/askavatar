"""Offline unit tests for Streamlit blind human evaluation annotation & persistence logic."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from app.human_review import (
    DEFAULT_BLIND_SAMPLE_PATH,
    REVIEW_STATUS_REVIEWED,
    REVIEW_STATUS_UNREVIEWED,
    _format_item_option,
    assert_strictly_blind_dataset,
    compute_review_summary,
    derive_relevance,
    export_completed_review,
    filtered_item_indices,
    find_resume_index,
    format_document_name,
    format_evidence_claim,
    format_passage_for_display,
    load_blind_sample,
    load_or_init_review_session,
    record_human_judgment,
    step_index,
    validate_ready_for_comparison,
)
from app.llm_judge import compare_human_and_llm


def _sample_blind_sheet() -> dict:
    return {
        "benchmark_version": "v1.1",
        "created_at": "2026-12-21T00:00:00+00:00",
        "sample_seed": 42,
        "sample_size": 3,
        "instructions": "Judge strictly from original chunk text.",
        "ground_truth_rubric": {"general_rules": ["Judge strictly from original text."]},
        "items": [
            {
                "review_id": "blind-0001",
                "question_id": "manual-02",
                "doc": "manual",
                "category": "direct",
                "question": "What principle underlies the First Step admission?",
                "evidence": {"a": "66 honesty"},
                "rubric_note": None,
                "chunk_id": "m-c1",
                "page_number": 66,
                "source_pages": [66],
                "text": "The principle behind this admission is honesty.",
                "human_supported_labels": [],
                "human_relevance": "",
                "human_notes": "",
            },
            {
                "review_id": "blind-0002",
                "question_id": "nist-18",
                "doc": "nist",
                "category": "multi",
                "question": "How do Current and Target Profiles feed a remediation plan?",
                "evidence": {
                    "a": "§3.1 actual versus desired outcomes",
                    "b": "§3.1 analyze gaps and plan actions",
                },
                "rubric_note": None,
                "chunk_id": "n-c1",
                "page_number": 11,
                "source_pages": [11],
                "text": "Current Profile specifies actual outcomes; Target Profile specifies desired outcomes.",
                "human_supported_labels": [],
                "human_relevance": "",
                "human_notes": "",
            },
            {
                "review_id": "blind-0003",
                "question_id": "manual-07",
                "doc": "manual",
                "category": "semantic",
                "question": "Why can hating oneself after acting out feel weirdly comforting?",
                "evidence": {"a": "15 reassurance that conscience still functions"},
                "rubric_note": None,
                "chunk_id": "m-c2",
                "page_number": 3,
                "source_pages": [3],
                "text": "Table of Contents\nAddiction Shame Cycle ...... 14",
                "human_supported_labels": [],
                "human_relevance": "",
                "human_notes": "",
            },
        ],
    }


def _matching_llm_key() -> dict:
    return {
        "benchmark_version": "v1.1",
        "sample_size": 3,
        "judge_model": "gpt-4.1",
        "judgments": {
            "blind-0001": {
                "question_id": "manual-02",
                "doc": "manual",
                "category": "direct",
                "chunk_id": "m-c1",
                "evidence": {"a": "66 honesty"},
                "llm_supported_labels": ["a"],
                "llm_relevance": "full",
                "llm_reasoning": "States honesty.",
            },
            "blind-0002": {
                "question_id": "nist-18",
                "doc": "nist",
                "category": "multi",
                "chunk_id": "n-c1",
                "evidence": {
                    "a": "§3.1 actual versus desired outcomes",
                    "b": "§3.1 analyze gaps and plan actions",
                },
                "llm_supported_labels": ["a"],
                "llm_relevance": "partial",
                "llm_reasoning": "Supports label a only.",
            },
            "blind-0003": {
                "question_id": "manual-07",
                "doc": "manual",
                "category": "semantic",
                "chunk_id": "m-c2",
                "evidence": {"a": "15 reassurance that conscience still functions"},
                "llm_supported_labels": [],
                "llm_relevance": "none",
                "llm_reasoning": "Table of contents entry only.",
            },
        },
    }


def test_derive_relevance_and_semantic_display_formatting() -> None:
    assert derive_relevance(["a"], ["a"]) == "full"
    assert derive_relevance(["a", "b"], ["a", "b"]) == "full"
    assert derive_relevance(["a"], ["a", "b"]) == "partial"
    assert derive_relevance([], ["a", "b"]) == "none"

    with pytest.raises(ValueError, match="Unknown evidence label"):
        derive_relevance(["z"], ["a"])

    assert format_document_name("manual") == "Recovery Manual"
    assert format_document_name("nist") == "NIST Cybersecurity Framework 2.0"
    assert format_evidence_claim("66 honesty") == "honesty"
    assert format_evidence_claim("§3.1 analyze gaps and plan actions") == "analyze gaps and plan actions"


def test_strict_blindness_enforcement_and_no_answer_key_reference() -> None:
    source = Path("app/human_review.py").read_text(encoding="utf-8")
    assert "human_review_sample_key.json" not in source
    assert "blind_review_judged_llm.json" not in source

    # Reject LLM answer key files and any item containing leaked metadata.
    with pytest.raises(ValueError, match="LLM answer key"):
        assert_strictly_blind_dataset(_matching_llm_key())

    for forbidden_field in ("llm_relevance", "llm_supported_labels", "contextual_summary", "distance", "rank", "config"):
        bad = _sample_blind_sheet()
        bad["items"][0][forbidden_field] = "leaked"
        with pytest.raises(ValueError, match="Blindness violation"):
            assert_strictly_blind_dataset(bad)

    # Verify the actual 60-item blind dataset on disk loads cleanly and passes blindness checks.
    if DEFAULT_BLIND_SAMPLE_PATH.exists():
        real_blind = load_blind_sample(DEFAULT_BLIND_SAMPLE_PATH)
        assert real_blind["sample_size"] == 60
        assert len(real_blind["items"]) == 60


def test_atomic_persistence_resume_editing_and_completion_gate(tmp_path: Path) -> None:
    blind_path = tmp_path / "human_review_sample_blind.json"
    progress_path = tmp_path / "human_review_annotations.json"
    completed_path = tmp_path / "human_review_completed.json"

    original_payload = _sample_blind_sheet()
    original_raw = json.dumps(original_payload, indent=2) + "\n"
    blind_path.write_text(original_raw, encoding="utf-8")

    session = load_or_init_review_session(blind_path=blind_path, progress_path=progress_path)
    summary0 = compute_review_summary(session)
    assert summary0["total"] == 3
    assert summary0["reviewed"] == 0
    assert summary0["unreviewed"] == 3
    assert summary0["is_complete"] is False
    assert find_resume_index(session) == 0

    # Unreviewed items are strictly distinct from irrelevant ('none') items.
    assert session["items"][0]["review_status"] == REVIEW_STATUS_UNREVIEWED
    assert session["items"][0]["human_relevance"] == ""
    assert session["items"][0]["human_no_supporting_evidence"] is False

    # Reject blank save (neither evidence nor explicit "No supporting evidence") and conflicting save.
    with pytest.raises(ValueError, match="Select at least one"):
        record_human_judgment(
            session,
            review_id="blind-0001",
            selected_labels=[],
            no_supporting_evidence=False,
            progress_path=progress_path,
            completed_path=completed_path,
        )
    with pytest.raises(ValueError, match="Cannot select both"):
        record_human_judgment(
            session,
            review_id="blind-0001",
            selected_labels=["a"],
            no_supporting_evidence=True,
            progress_path=progress_path,
            completed_path=completed_path,
        )

    # Save item 1 (Full) and item 2 (Partial, flagged uncertain).
    rec1 = record_human_judgment(
        session,
        review_id="blind-0001",
        selected_labels=["a"],
        no_supporting_evidence=False,
        notes="Clear direct statement.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert rec1["review_status"] == REVIEW_STATUS_REVIEWED
    assert rec1["human_relevance"] == "full"

    rec2 = record_human_judgment(
        session,
        review_id="blind-0002",
        selected_labels=["a"],
        no_supporting_evidence=False,
        uncertain=True,
        notes="Double-check whether action plan is implied.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert rec2["human_relevance"] == "partial"
    assert rec2["human_uncertain"] is True

    # Final comparison export is blocked while item 3 remains unreviewed.
    assert not completed_path.exists()
    with pytest.raises(ValueError, match="Final comparison is blocked: 1 of 3"):
        validate_ready_for_comparison(session)
    with pytest.raises(ValueError, match="Final comparison is blocked"):
        export_completed_review(session, completed_path)

    # Simulate an interrupted session and resume from disk.
    resumed = load_or_init_review_session(blind_path=blind_path, progress_path=progress_path)
    assert find_resume_index(resumed) == 2
    assert filtered_item_indices(resumed, "unreviewed") == [2]
    assert filtered_item_indices(resumed, "uncertain") == [1]
    assert step_index([0, 1, 2], 0, +1) == 1
    assert step_index([0, 1, 2], 1, -1) == 0
    assert step_index([2], 1, +1) == 2

    # Edit previously saved item 2 (clear uncertainty flag, keep partial).
    edited = record_human_judgment(
        resumed,
        review_id="blind-0002",
        selected_labels=["a"],
        no_supporting_evidence=False,
        uncertain=False,
        notes="Confirmed: only label a is present.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert edited["human_uncertain"] is False
    assert not completed_path.exists()

    # Review final item 3 explicitly as "No supporting evidence" -> unlocks completion & export.
    rec3 = record_human_judgment(
        resumed,
        review_id="blind-0003",
        selected_labels=[],
        no_supporting_evidence=True,
        notes="TOC listing only.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert rec3["review_status"] == REVIEW_STATUS_REVIEWED
    assert rec3["human_relevance"] == "none"
    assert rec3["human_no_supporting_evidence"] is True
    assert completed_path.exists()

    # Original blind dataset must remain byte-for-byte unmodified.
    assert blind_path.read_text(encoding="utf-8") == original_raw

    # Exported completion file is directly compatible with app.llm_judge.compare_human_and_llm.
    completed_data = json.loads(completed_path.read_text(encoding="utf-8"))
    calibration = compare_human_and_llm(completed_data, _matching_llm_key())
    assert calibration["sample_size"] == 3
    assert calibration["disagreement_count"] == 0
    assert calibration["overall"]["exact_label_agreement"] == 1.0
    assert calibration["overall"]["binary_relevance"]["cohens_kappa"] == 1.0


def test_format_passage_for_display_preserves_content_and_structure() -> None:
    worksheet_text = (
        "Discuss this with your facilitator. \n"
        "________________________________________________________________________\n"
        "____________________________________________________________ \n"
        " \n"
        " \n"
        "Examples of Triggers: \n"
        "▪ People - My mother  \n"
        "Your example: _______________ \n"
        "1. First item\n"
        "2. Second item\n"
        " \n"
        " \n"
        " \n"
    )
    cleaned = format_passage_for_display(worksheet_text)
    assert "___" not in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned == (
        "Discuss this with your facilitator.\n\n"
        "Examples of Triggers:\n"
        "▪ People - My mother\n"
        "Your example:\n"
        "1. First item\n"
        "2. Second item"
    )
    # Single/double underscores (non-decorative) stay intact.
    assert format_passage_for_display("Keep snake_case and __init__ intact.") == (
        "Keep snake_case and __init__ intact."
    )

    # Every item in the real 60-item dataset preserves all non-underscore tokens verbatim.
    if DEFAULT_BLIND_SAMPLE_PATH.exists():
        import re

        real_blind = load_blind_sample(DEFAULT_BLIND_SAMPLE_PATH)
        for item in real_blind["items"]:
            raw = item["text"]
            cleaned_item = format_passage_for_display(raw)
            assert "___" not in cleaned_item
            assert "\n\n\n" not in cleaned_item
            raw_tokens = re.sub(r"_{3,}", " ", raw).split()
            cleaned_tokens = cleaned_item.split()
            assert cleaned_tokens == raw_tokens, f"Token mismatch on {item['review_id']}"


def test_jump_option_hides_derived_relevance() -> None:
    reviewed_full = {
        "doc": "manual",
        "review_status": REVIEW_STATUS_REVIEWED,
        "human_relevance": "full",
        "human_uncertain": False,
    }
    reviewed_flagged = {
        "doc": "nist",
        "review_status": REVIEW_STATUS_REVIEWED,
        "human_relevance": "partial",
        "human_uncertain": True,
    }
    unreviewed = {
        "doc": "manual",
        "review_status": REVIEW_STATUS_UNREVIEWED,
        "human_relevance": "",
        "human_uncertain": False,
    }
    opt_full = _format_item_option(0, reviewed_full)
    opt_flagged = _format_item_option(1, reviewed_flagged)
    opt_unreviewed = _format_item_option(2, unreviewed)

    assert opt_full == "#01 (Manual) — Reviewed"
    assert opt_flagged == "#02 (NIST) — Reviewed · Flagged"
    assert opt_unreviewed == "#03 (Manual) — Unreviewed"
    for label in (opt_full, opt_flagged, opt_unreviewed):
        for derived in ("FULL", "PARTIAL", "NONE"):
            assert derived not in label.upper()


def _strip_volatile_fields(payload: dict) -> dict:
    """Remove timestamps and temp file paths when comparing evaluation equivalence."""
    normalized = copy.deepcopy(payload)
    normalized.pop("updated_at", None)
    normalized.pop("completed_at", None)
    normalized.pop("source_blind_file", None)
    for item in normalized.get("items", []):
        item.pop("reviewed_at", None)
    return normalized


def _run_review_app_script(b_path: str, p_path: str, c_path: str) -> None:
    from pathlib import Path
    from app.human_review import render_app

    render_app(Path(b_path), Path(p_path), Path(c_path))


def test_streamlit_app_renders_offline_with_apptest(tmp_path: Path) -> None:
    """Verify refactored layout, hidden derived relevance, validation, and navigation."""
    from streamlit.testing.v1 import AppTest

    sheet = _sample_blind_sheet()
    sheet["items"][0]["text"] = (
        "The principle behind this admission is honesty.\n"
        "________________________________________________________________________\n\n\n"
        "Reflect on this principle."
    )

    blind_path = tmp_path / "blind.json"
    progress_path = tmp_path / "progress.json"
    completed_path = tmp_path / "completed.json"
    blind_path.write_text(json.dumps(sheet), encoding="utf-8")

    at = AppTest.from_function(
        _run_review_app_script,
        args=(str(blind_path), str(progress_path), str(completed_path)),
    )
    at.run(timeout=15)
    assert not at.exception

    # 1. Compact header, question, cleaned passage, and original-text expander.
    main_markdown = "\n".join(m.value for m in at.main.markdown)
    assert "Recovery Manual" in main_markdown
    assert "Item 1 of 3" in main_markdown
    assert "What principle underlies the First Step admission?" in main_markdown
    assert "The principle behind this admission is honesty." in main_markdown
    assert "Reflect on this principle." in main_markdown
    assert "___" not in main_markdown
    assert any("___" in t.value and "honesty" in t.value for t in at.text)
    assert any("View original text" in e.label for e in at.expander)
    assert any("Optional reviewer comments" in e.label for e in at.expander)

    # 2. Simplified evidence selection: no "Evidence Assessment", no "Label a" prefix, no preselection.
    assert "What does this passage support?" in main_markdown
    assert "Evidence Assessment" not in main_markdown
    assert "Label a" not in main_markdown
    ev_box = at.checkbox(key="ev_blind-0001_a")
    none_box = at.checkbox(key="none_blind-0001")
    flag_box = at.checkbox(key="unc_blind-0001")
    assert ev_box.label == "honesty"
    assert ev_box.value is False
    assert none_box.label == "None of the above"
    assert none_box.value is False
    assert flag_box.label == "Flag for review"
    assert flag_box.value is False

    # 3. Derived relevance must never appear in main or sidebar during annotation.
    all_visible_text = "\n".join(
        [*(m.value for m in at.markdown), *(c.value for c in at.caption)]
    )
    assert "Derived Relevance" not in all_visible_text
    assert "Saved relevance" not in all_visible_text

    # Comparison export button must be disabled before all items are reviewed.
    sidebar_export = [
        b for b in at.sidebar.button if "export final comparison file" in b.label.lower()
    ]
    assert len(sidebar_export) == 1
    assert sidebar_export[0].disabled is True

    # 4. Validation prevents saving an unanswered item (never auto-classifies as NONE).
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    assert "None of the above" in at.error[0].value
    assert not progress_path.exists()
    assert any("Item 1 of 3" in m.value for m in at.main.markdown)

    # 5. Mutually exclusive checkboxes: checking claim then "None of the above" clears claim.
    at.checkbox(key="ev_blind-0001_a").check().run(timeout=15)
    assert at.checkbox(key="ev_blind-0001_a").value is True
    assert at.checkbox(key="none_blind-0001").value is False
    # Derived relevance still hidden after selection!
    assert "Derived Relevance" not in "\n".join(m.value for m in at.markdown)
    assert "FULL" not in "\n".join(m.value for m in at.main.markdown)

    at.checkbox(key="none_blind-0001").check().run(timeout=15)
    assert at.checkbox(key="none_blind-0001").value is True
    assert at.checkbox(key="ev_blind-0001_a").value is False
    assert "NONE" not in "\n".join(m.value for m in at.main.markdown)

    # Check claim again and save -> advances to item 2 without showing derived relevance.
    at.checkbox(key="ev_blind-0001_a").check().run(timeout=15)
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert progress_path.exists()
    assert not completed_path.exists()
    assert any("Item 2 of 3" in m.value for m in at.main.markdown)
    assert at.checkbox(key="ev_blind-0002_a").value is False
    assert at.checkbox(key="ev_blind-0002_b").value is False
    assert at.checkbox(key="none_blind-0002").value is False

    # Sidebar jump selector moves cleanly and preserves unreviewed state.
    at.selectbox(key="jump_to_item").select(2).run(timeout=15)
    assert not at.exception
    assert any("Item 3 of 3" in m.value for m in at.main.markdown)
    assert at.checkbox(key="ev_blind-0003_a").value is False
    assert at.checkbox(key="none_blind-0003").value is False


def test_refactored_ui_produces_identical_evaluation_results_to_backend(tmp_path: Path) -> None:
    """Verify UI saves byte-equivalent evaluation records for FULL, PARTIAL, NONE, and flagged."""
    from streamlit.testing.v1 import AppTest

    sheet = _sample_blind_sheet()

    # Path A: Run all 3 items through the refactored Streamlit UI.
    ui_blind = tmp_path / "ui_blind.json"
    ui_progress = tmp_path / "ui_progress.json"
    ui_completed = tmp_path / "ui_completed.json"
    ui_blind.write_text(json.dumps(sheet), encoding="utf-8")

    at = AppTest.from_function(
        _run_review_app_script,
        args=(str(ui_blind), str(ui_progress), str(ui_completed)),
    )
    at.run(timeout=15)
    assert not at.exception

    # Item 1 (FULL): claim a + note.
    at.checkbox(key="ev_blind-0001_a").check().run(timeout=15)
    at.text_area(key="notes_blind-0001").set_value("Direct match on honesty.").run(timeout=15)
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert any("Item 2 of 3" in m.value for m in at.main.markdown)

    # Navigate back with Previous -> saved selection and note MUST be preserved.
    at.button(key="nav_prev").click().run(timeout=15)
    assert not at.exception
    assert any("Item 1 of 3" in m.value for m in at.main.markdown)
    assert at.checkbox(key="ev_blind-0001_a").value is True
    assert at.checkbox(key="none_blind-0001").value is False
    assert at.checkbox(key="unc_blind-0001").value is False
    assert at.text_area(key="notes_blind-0001").value == "Direct match on honesty."

    # Re-advance to Item 2 via Save & Next.
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert any("Item 2 of 3" in m.value for m in at.main.markdown)

    # Item 2 (PARTIAL + flagged): claim a only + Flag for review + note.
    at.checkbox(key="ev_blind-0002_a").check().run(timeout=15)
    at.checkbox(key="unc_blind-0002").check().run(timeout=15)
    at.text_area(key="notes_blind-0002").set_value("Check gap analysis wording.").run(timeout=15)
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert any("Item 3 of 3" in m.value for m in at.main.markdown)

    # Navigate back to Item 2 -> partial + flagged + note MUST be preserved.
    at.button(key="nav_prev").click().run(timeout=15)
    assert not at.exception
    assert at.checkbox(key="ev_blind-0002_a").value is True
    assert at.checkbox(key="ev_blind-0002_b").value is False
    assert at.checkbox(key="none_blind-0002").value is False
    assert at.checkbox(key="unc_blind-0002").value is True
    assert at.text_area(key="notes_blind-0002").value == "Check gap analysis wording."

    # Re-advance to Item 3.
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert any("Item 3 of 3" in m.value for m in at.main.markdown)

    # Item 3 (NONE): None of the above + note -> triggers completion export.
    at.checkbox(key="none_blind-0003").check().run(timeout=15)
    at.text_area(key="notes_blind-0003").set_value("TOC entry only.").run(timeout=15)
    at.button(key="nav_save").click().run(timeout=15)
    assert not at.exception
    assert ui_completed.exists()

    # Path B: Run the exact same selections directly through existing backend logic.
    ref_blind = tmp_path / "ref_blind.json"
    ref_progress = tmp_path / "ref_progress.json"
    ref_completed = tmp_path / "ref_completed.json"
    ref_blind.write_text(json.dumps(sheet), encoding="utf-8")

    ref_session = load_or_init_review_session(blind_path=ref_blind, progress_path=ref_progress)
    record_human_judgment(
        ref_session,
        review_id="blind-0001",
        selected_labels=["a"],
        no_supporting_evidence=False,
        uncertain=False,
        notes="Direct match on honesty.",
        progress_path=ref_progress,
        completed_path=ref_completed,
    )
    record_human_judgment(
        ref_session,
        review_id="blind-0002",
        selected_labels=["a"],
        no_supporting_evidence=False,
        uncertain=True,
        notes="Check gap analysis wording.",
        progress_path=ref_progress,
        completed_path=ref_completed,
    )
    record_human_judgment(
        ref_session,
        review_id="blind-0003",
        selected_labels=[],
        no_supporting_evidence=True,
        uncertain=False,
        notes="TOC entry only.",
        progress_path=ref_progress,
        completed_path=ref_completed,
    )

    ui_progress_data = json.loads(ui_progress.read_text(encoding="utf-8"))
    ref_progress_data = json.loads(ref_progress.read_text(encoding="utf-8"))
    assert _strip_volatile_fields(ui_progress_data) == _strip_volatile_fields(ref_progress_data)

    ui_completed_data = json.loads(ui_completed.read_text(encoding="utf-8"))
    ref_completed_data = json.loads(ref_completed.read_text(encoding="utf-8"))
    assert _strip_volatile_fields(ui_completed_data) == _strip_volatile_fields(ref_completed_data)

    # Confirm exact derived relevance values and calibration metrics match identically.
    assert [it["human_relevance"] for it in ui_completed_data["items"]] == ["full", "partial", "none"]
    assert [it["human_uncertain"] for it in ui_completed_data["items"]] == [False, True, False]
    assert ui_completed_data["review_progress"]["by_relevance"] == {
        "full": 1,
        "partial": 1,
        "none": 1,
    }
    assert compare_human_and_llm(ui_completed_data, _matching_llm_key()) == compare_human_and_llm(
        ref_completed_data, _matching_llm_key()
    )
