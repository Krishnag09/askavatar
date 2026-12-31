"""Offline tests for the AskAvatar V2 graded-relevance pilot."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from app.eval_v2 import (
    DEFAULT_V1_CALIBRATION_PATH,
    DEFAULT_V2_GEMINI_CACHE_PATH,
    DEFAULT_V2_GEMINI_MODEL,
    DEFAULT_V2_GEMINI_OUTPUT_PATH,
    DEFAULT_V2_GEMINI_REPORT_PATH,
    DEFAULT_V2_HUMAN_COMPLETED_PATH,
    DEFAULT_V2_LLM_CACHE_PATH,
    DEFAULT_V2_LLM_OUTPUT_PATH,
    DEFAULT_V2_REPORT_PATH,
    REVIEW_STATUS_REVIEWED,
    REVIEW_STATUS_UNREVIEWED,
    V2_JUDGE_SYSTEM_PROMPT,
    V2_JUDGMENT_JSON_SCHEMA,
    V2_PROMPT_VERSION,
    V2_REQUIRED_CATEGORIES,
    _guard_protected_paths,
    assert_strictly_blind_v2_dataset,
    build_v2_pilot_datasets,
    compare_v2_human_and_llm,
    compare_v2_three_way,
    compute_confusion_matrix_3x3,
    compute_dcg_at_k,
    compute_linearly_weighted_cohens_kappa,
    compute_ndcg_at_k,
    compute_pairwise_rating_comparison,
    compute_v2_review_summary,
    export_v2_completed_review,
    extract_top_k_unique_passages,
    filtered_v2_item_indices,
    find_v2_resume_index,
    format_v2_calibration_report,
    format_v2_three_way_report,
    gemini_api_client,
    judge_v2_pilot_dataset,
    load_dotenv_if_present,
    load_or_init_v2_review_session,
    main as eval_v2_main,
    record_v2_human_judgment,
    request_v2_gemini_judgment,
    resolve_v2_provider_paths,
    select_pilot_questions,
    validate_v2_judgment_payload,
    validate_v2_ready_for_comparison,
)
from app.evaluation import DEFAULT_EVAL_DIR, QUESTIONS_FILENAME, RAW_RETRIEVAL_FILENAME, load_jsonl


def _synthetic_questions_and_retrieval() -> tuple[list[dict], list[dict], dict]:
    """Create a minimal 12-question (6 manual + 6 nist) benchmark fixture."""
    categories = ["direct", "semantic", "multi", "scenario", "ambiguous", "negative"]
    questions: list[dict] = []
    raw_rows: list[dict] = []

    for doc in ("manual", "nist"):
        for idx, cat in enumerate(categories, start=1):
            qid = f"{doc}-{idx:02d}"
            if cat == "negative":
                evidence = {}
            elif cat == "multi":
                evidence = {"a": "10 first claim", "b": "20 second claim"}
            else:
                evidence = {"a": "10 main claim"}
            questions.append(
                {
                    "id": qid,
                    "doc": doc,
                    "category": cat,
                    "question": f"Sample {cat} question for {doc} #{idx}?",
                    "evidence": evidence,
                }
            )
            raw_rows.append(
                {
                    "id": qid,
                    "doc": doc,
                    "category": cat,
                    "question": f"Sample {cat} question for {doc} #{idx}?",
                    "config": "v3",
                    "collection_name": f"{doc}_v3",
                    "hits": [
                        {
                            "rank": 1,
                            "chunk_id": f"{qid}-c1",
                            "text": f"Passage 1 for {qid} with explicit supporting facts.",
                            "page_number": 10,
                            "source_pages": [10],
                            "content_type": "body",
                            "distance": 0.21,
                        },
                        {
                            "rank": 2,
                            "chunk_id": f"{qid}-c1",  # duplicate chunk_id should be skipped
                            "text": f"Passage 1 for {qid} with explicit supporting facts.",
                            "page_number": 10,
                            "source_pages": [10],
                            "content_type": "body",
                            "distance": 0.22,
                        },
                        {
                            "rank": 3,
                            "chunk_id": f"{qid}-c2",
                            "text": f"Passage 2 for {qid} with partial context.",
                            "page_number": 11,
                            "source_pages": [11],
                            "content_type": "body",
                            "distance": 0.30,
                        },
                        {
                            "rank": 4,
                            "chunk_id": f"{qid}-c2-dup-text",  # duplicate normalized text
                            "text": f"Passage 2   for {qid}\nwith partial context.",
                            "page_number": 12,
                            "source_pages": [12],
                            "content_type": "body",
                            "distance": 0.31,
                        },
                        {
                            "rank": 5,
                            "chunk_id": f"{qid}-c3",
                            "text": f"Passage 3 for {qid} with unrelated background.",
                            "page_number": 13,
                            "source_pages": [13],
                            "content_type": "body",
                            "distance": 0.45,
                        },
                    ],
                }
            )

    v1_calibration = {
        "disagreements": [
            {"question_id": "manual-01"},
            {"question_id": "manual-03"},
            {"question_id": "manual-03"},
            {"question_id": "nist-02"},
            {"question_id": "nist-04"},
        ]
    }
    return questions, raw_rows, v1_calibration


def test_deterministic_sampling_and_top3_deduplication() -> None:
    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()

    # Deterministic sampling produces identical output across runs with the same seed.
    pilot_a, blind_a, manifest_a = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        retrieval_config="v3",
        per_doc=5,
        top_k=3,
        seed=42,
    )
    pilot_b, blind_b, manifest_b = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        retrieval_config="v3",
        per_doc=5,
        top_k=3,
        seed=42,
    )

    assert pilot_a["question_count"] == 10
    assert pilot_a["item_count"] == 30
    assert [it["review_id"] for it in pilot_a["items"]] == [
        it["review_id"] for it in pilot_b["items"]
    ]
    assert [it["review_id"] for it in blind_a["items"]] == [
        it["review_id"] for it in blind_b["items"]
    ]
    assert manifest_a["by_doc"] == {"manual": 5, "nist": 5}
    for cat in V2_REQUIRED_CATEGORIES:
        assert manifest_a["by_category"][cat] >= 2
    assert manifest_a["v1_disagreement_question_count"] == 4

    # Negative questions must never be selected.
    assert all(q["category"] != "negative" for q in manifest_a["questions"])

    # Deduplication skips duplicate chunk_id (rank 2) and duplicate normalized text (rank 4),
    # preserving original retrieval ranks [1, 3, 5] and pilot ranks [1, 2, 3].
    first_q_items = [it for it in pilot_a["items"] if it["question_id"] == pilot_a["questions"][0]["question_id"]]
    assert [it["pilot_rank"] for it in first_q_items] == [1, 2, 3]
    assert [it["original_rank"] for it in first_q_items] == [1, 3, 5]
    assert len({it["chunk_id"] for it in first_q_items}) == 3

    # Presentation order is randomized relative to canonical rank-ordered items.
    canonical_order = [it["review_id"] for it in pilot_a["items"]]
    blind_order = [it["review_id"] for it in blind_a["items"]]
    assert set(blind_order) == set(canonical_order)
    assert blind_order != canonical_order

    # Blind sheet strictly strips ranks, distances, config, and LLM fields.
    assert_strictly_blind_v2_dataset(blind_a)
    for bad_field in ("original_rank", "pilot_rank", "distance", "config", "llm_score"):
        leaked = json.loads(json.dumps(blind_a))
        leaked["items"][0][bad_field] = 1
        with pytest.raises(ValueError, match="V2 blindness violation"):
            assert_strictly_blind_v2_dataset(leaked)


def test_extract_top_k_unique_passages_rejects_insufficient_unique_hits() -> None:
    hits = [
        {"rank": 1, "chunk_id": "a", "text": "Same text."},
        {"rank": 2, "chunk_id": "b", "text": "Same   text.\n"},
        {"rank": 3, "chunk_id": "c", "text": "Second distinct passage."},
    ]
    with pytest.raises(ValueError, match="Only 2 unique passage"):
        extract_top_k_unique_passages(hits, top_k=3)


def test_real_stored_benchmark_produces_valid_30_item_v2_pilot() -> None:
    q_path = DEFAULT_EVAL_DIR / QUESTIONS_FILENAME
    raw_path = DEFAULT_EVAL_DIR / RAW_RETRIEVAL_FILENAME
    if not (q_path.exists() and raw_path.exists()):
        pytest.skip("Stored V1 evaluation files not present")

    questions = load_jsonl(q_path)
    raw_rows = load_jsonl(raw_path)
    v1_cal = (
        json.loads(DEFAULT_V1_CALIBRATION_PATH.read_text(encoding="utf-8"))
        if DEFAULT_V1_CALIBRATION_PATH.exists()
        else None
    )
    pilot, blind, manifest = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        retrieval_config="v3",
        per_doc=5,
        top_k=3,
        seed=42,
    )
    assert pilot["question_count"] == 10
    assert pilot["item_count"] == 30
    assert blind["sample_size"] == 30
    assert manifest["by_doc"] == {"manual": 5, "nist": 5}
    for cat in V2_REQUIRED_CATEGORIES:
        assert manifest["by_category"].get(cat, 0) >= 2
    if v1_cal is not None:
        assert manifest["v1_disagreement_question_count"] >= 8
    assert_strictly_blind_v2_dataset(blind)


def test_v2_grading_validation_and_judge_caching_offline(tmp_path: Path) -> None:
    passage = "Honesty is the core principle of the First Step admission."

    valid_full = validate_v2_judgment_payload(
        {
            "score": 2,
            "rationale": "Explicitly identifies honesty as the core principle.",
            "supporting_evidence": ["Honesty is the core principle"],
        },
        original_text=passage,
    )
    assert valid_full["score"] == 2
    assert valid_full["supporting_evidence"] == ["Honesty is the core principle"]

    valid_zero = validate_v2_judgment_payload(
        {
            "score": 0,
            "rationale": "Does not address the question.",
            "supporting_evidence": [],
        },
        original_text=passage,
    )
    assert valid_zero["score"] == 0

    # Reject booleans, out-of-range scores, non-empty evidence on score 0, missing/fabricated quotes on score > 0.
    with pytest.raises(ValueError, match="Invalid V2 score"):
        validate_v2_judgment_payload(
            {"score": True, "rationale": "x", "supporting_evidence": ["Honesty"]},
            original_text=passage,
        )
    with pytest.raises(ValueError, match="Invalid V2 score"):
        validate_v2_judgment_payload(
            {"score": 3, "rationale": "x", "supporting_evidence": ["Honesty"]},
            original_text=passage,
        )
    with pytest.raises(ValueError, match="must be empty"):
        validate_v2_judgment_payload(
            {"score": 0, "rationale": "x", "supporting_evidence": ["Honesty"]},
            original_text=passage,
        )
    with pytest.raises(ValueError, match="at least one verbatim excerpt"):
        validate_v2_judgment_payload(
            {"score": 1, "rationale": "x", "supporting_evidence": []},
            original_text=passage,
        )
    with pytest.raises(ValueError, match="not found verbatim"):
        validate_v2_judgment_payload(
            {"score": 2, "rationale": "x", "supporting_evidence": ["fabricated quote not in passage"]},
            original_text=passage,
        )

    # Dry-run & cached offline execution with injected judge_fn.
    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    pilot, _, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    cache_path = tmp_path / "llm_judge_cache.json"

    _, dry_stats = judge_v2_pilot_dataset(pilot, cache_path=cache_path, dry_run=True)
    assert dry_stats.dry_run is True
    assert dry_stats.total_items == 6
    assert dry_stats.judged_count == 0
    assert dry_stats.input_tokens > 0
    assert dry_stats.estimated_total_cost_usd is not None
    assert not cache_path.exists()

    calls: list[str] = []

    def _fake_judge(model: str, sys_p: str, usr_p: str, rid: str):
        calls.append(rid)
        if rid.endswith("1") or rid.endswith("4"):
            return (
                {
                    "score": 2,
                    "rationale": "Full support.",
                    "supporting_evidence": ["explicit supporting facts"],
                },
                120,
                30,
            )
        if rid.endswith("2") or rid.endswith("5"):
            return (
                {
                    "score": 1,
                    "rationale": "Partial context.",
                    "supporting_evidence": ["partial context"],
                },
                115,
                28,
            )
        return (
            {
                "score": 0,
                "rationale": "Unrelated background.",
                "supporting_evidence": [],
            },
            110,
            20,
        )

    out1, stats1 = judge_v2_pilot_dataset(
        pilot,
        cache_path=cache_path,
        retry_base_seconds=0.0,
        judge_fn=_fake_judge,
    )
    assert stats1.judged_count == 6
    assert stats1.reused_count == 0
    assert stats1.failed_count == 0
    assert len(calls) == 6
    assert out1["score_counts"] == {"0": 2, "1": 2, "2": 2}

    # Re-run reuses cache with zero additional calls.
    calls.clear()
    out2, stats2 = judge_v2_pilot_dataset(
        pilot,
        cache_path=cache_path,
        retry_base_seconds=0.0,
        judge_fn=_fake_judge,
    )
    assert stats2.judged_count == 0
    assert stats2.reused_count == 6
    assert len(calls) == 0
    assert out2["judgments"] == out1["judgments"]


def test_metrics_linear_kappa_confusion_matrix_ndcg_and_incomplete_gate() -> None:
    # 1. Perfect agreement -> linear kappa = 1.0
    assert math.isclose(compute_linearly_weighted_cohens_kappa([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)

    # 2. Hand-verified linearly weighted kappa:
    # Human = [0, 0, 1, 1, 2, 2], LLM = [0, 1, 1, 2, 2, 2]
    # Confusion matrix:
    #   H=0: [1, 1, 0] (row=2)
    #   H=1: [0, 1, 1] (row=2)
    #   H=2: [0, 0, 2] (row=2)
    # Cols: C0=1, C1=2, C2=3; N=6
    # D_o = (0.5*1 + 0.5*1) / 6 = 1/6
    # D_e = [ 2*(1*0 + 2*0.5 + 3*1.0) + 2*(1*0.5 + 2*0 + 3*0.5) + 2*(1*1.0 + 2*0.5 + 3*0) ] / 36
    #     = [ 2*(4.0) + 2*(2.0) + 2*(2.0) ] / 36 = 16 / 36 = 4/9
    # kappa = 1 - (1/6) / (4/9) = 1 - 9/24 = 15/24 = 0.625
    h = [0, 0, 1, 1, 2, 2]
    l = [0, 1, 1, 2, 2, 2]
    cm = compute_confusion_matrix_3x3(h, l)
    assert cm == [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
    assert math.isclose(compute_linearly_weighted_cohens_kappa(h, l), 0.625, rel_tol=1e-9)

    # 3. Adjacent disagreement yields higher linearly weighted kappa than extreme disagreement.
    kappa_adj = compute_linearly_weighted_cohens_kappa([0, 1, 2, 2], [1, 1, 2, 2])
    kappa_ext = compute_linearly_weighted_cohens_kappa([0, 1, 2, 2], [2, 1, 2, 2])
    assert kappa_adj > kappa_ext

    # 4. nDCG@3 exact math (gain = 2^rel - 1, discount = log2(rank + 1)):
    # Ideal order [2, 1, 0] -> nDCG@3 = 1.0
    dcg_ideal, idcg_ideal, ndcg_ideal = compute_ndcg_at_k([2, 1, 0], k=3)
    assert math.isclose(dcg_ideal, 3.0 / math.log2(2) + 1.0 / math.log2(3), rel_tol=1e-9)
    assert math.isclose(idcg_ideal, dcg_ideal, rel_tol=1e-9)
    assert ndcg_ideal is not None and math.isclose(ndcg_ideal, 1.0, rel_tol=1e-9)

    # Reversed order [0, 1, 2] -> DCG = 1/log2(3) + 3/log2(4), IDCG = 3/log2(2) + 1/log2(3)
    dcg_rev, idcg_rev, ndcg_rev = compute_ndcg_at_k([0, 1, 2], k=3)
    expected_dcg_rev = 1.0 / math.log2(3) + 3.0 / math.log2(4)
    expected_idcg_rev = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    assert math.isclose(dcg_rev, expected_dcg_rev, rel_tol=1e-9)
    assert math.isclose(idcg_rev, expected_idcg_rev, rel_tol=1e-9)
    assert ndcg_rev is not None and math.isclose(ndcg_rev, expected_dcg_rev / expected_idcg_rev, rel_tol=1e-9)

    # All-zero question -> IDCG = 0, nDCG = None (reported separately).
    dcg_z, idcg_z, ndcg_z = compute_ndcg_at_k([0, 0, 0], k=3)
    assert dcg_z == 0.0 and idcg_z == 0.0 and ndcg_z is None

    # 5. Full comparison report + incomplete review gate.
    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    pilot, blind, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    # Build complete LLM judgments (q1: [2, 1, 0], q2: [0, 0, 0]).
    q1_id = pilot["questions"][0]["question_id"]
    q2_id = pilot["questions"][1]["question_id"]
    llm_scores_by_q = {q1_id: [2, 1, 0], q2_id: [0, 0, 0]}
    human_scores_by_q = {q1_id: [1, 2, 0], q2_id: [0, 0, 0]}  # swapped top-2 on q1; all-zero on q2

    llm_judgments = {"judge_model": "gpt-4.1", "prompt_version": "v2-graded-1.0", "judgments": {}}
    for item in pilot["items"]:
        sc = llm_scores_by_q[item["question_id"]][item["pilot_rank"] - 1]
        llm_judgments["judgments"][item["review_id"]] = {
            "review_id": item["review_id"],
            "question_id": item["question_id"],
            "doc": item["doc"],
            "category": item["category"],
            "chunk_id": item["chunk_id"],
            "pilot_rank": item["pilot_rank"],
            "original_rank": item["original_rank"],
            "score": sc,
            "rationale": f"Score {sc}.",
            "supporting_evidence": ["Passage"] if sc > 0 else [],
        }

    # Incomplete human review MUST block comparison.
    with pytest.raises(ValueError, match="V2 comparison is blocked"):
        compare_v2_human_and_llm(
            pilot_dataset=pilot,
            human_completed=blind,
            llm_judgments=llm_judgments,
        )

    # Complete all 6 human reviews.
    pilot_by_rid = {it["review_id"]: it for it in pilot["items"]}
    for item in blind["items"]:
        base = pilot_by_rid[item["review_id"]]
        sc = human_scores_by_q[base["question_id"]][base["pilot_rank"] - 1]
        record_v2_human_judgment(
            blind,
            review_id=item["review_id"],
            score=sc,
            uncertain=(base["pilot_rank"] == 1),
            notes=f"Note for {item['review_id']}",
        )

    report = compare_v2_human_and_llm(
        pilot_dataset=pilot,
        human_completed=blind,
        llm_judgments=llm_judgments,
    )
    assert report["item_count"] == 6
    assert report["question_count"] == 2
    assert report["overall"]["exact_rating_agreement"] == round(4 / 6, 4)
    assert report["disagreement_summary"]["total"] == 2
    assert report["disagreement_summary"]["adjacent"] == 2
    assert report["disagreement_summary"]["extreme"] == 0
    assert report["overall"]["ndcg_at_3"]["human"]["all_zero_questions"] == [q2_id]
    assert report["overall"]["ndcg_at_3"]["llm"]["all_zero_questions"] == [q2_id]
    assert report["overall"]["ndcg_at_3"]["llm"]["mean_ndcg_at_3_excluding_all_zero"] == 1.0
    assert report["overall"]["ndcg_at_3"]["human"]["mean_ndcg_at_3_excluding_all_zero"] < 1.0
    assert "limited strictly to the three judged passages" in report["ndcg_methodology"]["ideal_ranking_scope"]
    summary_text = format_v2_calibration_report(report)
    assert "Linearly weighted Cohen's Kappa" in summary_text
    assert "pool-limited IDCG@3" in summary_text


def test_v2_persistence_resume_and_ui_strict_blindness(tmp_path: Path) -> None:
    # Human review UI source must never reference hidden V2 LLM judgments file.
    ui_source = Path("app/human_review.py").read_text(encoding="utf-8")
    assert "llm_judgments.json" not in ui_source

    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    _, blind, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    blind_path = tmp_path / "human_review_blind.json"
    progress_path = tmp_path / "human_review_annotations.json"
    completed_path = tmp_path / "human_review_completed.json"
    original_raw = json.dumps(blind, indent=2) + "\n"
    blind_path.write_text(original_raw, encoding="utf-8")

    session = load_or_init_v2_review_session(blind_path=blind_path, progress_path=progress_path)
    assert find_v2_resume_index(session) == 0
    assert compute_v2_review_summary(session)["is_complete"] is False

    # Reject saving without an explicit rating (never auto-classifies as 0).
    with pytest.raises(ValueError, match="Select a rating"):
        record_v2_human_judgment(
            session,
            review_id=session["items"][0]["review_id"],
            score=None,
            progress_path=progress_path,
            completed_path=completed_path,
        )

    # Save first item as 0 (No support) and second item as 1 (Partial, flagged).
    r0 = record_v2_human_judgment(
        session,
        review_id=session["items"][0]["review_id"],
        score=0,
        notes="Irrelevant background.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert r0["review_status"] == REVIEW_STATUS_REVIEWED
    assert r0["human_score"] == 0

    record_v2_human_judgment(
        session,
        review_id=session["items"][1]["review_id"],
        score=1,
        uncertain=True,
        notes="Partial match.",
        progress_path=progress_path,
        completed_path=completed_path,
    )
    assert not completed_path.exists()

    # Incomplete session blocks validation & export.
    with pytest.raises(ValueError, match="V2 comparison is blocked: 4 of 6"):
        validate_v2_ready_for_comparison(session)
    with pytest.raises(ValueError, match="V2 comparison is blocked"):
        export_v2_completed_review(session, completed_path)

    # Resume from disk preserves saved ratings, flags, and resume cursor.
    resumed = load_or_init_v2_review_session(blind_path=blind_path, progress_path=progress_path)
    assert find_v2_resume_index(resumed) == 2
    assert filtered_v2_item_indices(resumed, "unreviewed") == [2, 3, 4, 5]
    assert filtered_v2_item_indices(resumed, "uncertain") == [1]

    # Finish remaining items -> unlocks automatic completion export.
    for idx in range(2, 6):
        record_v2_human_judgment(
            resumed,
            review_id=resumed["items"][idx]["review_id"],
            score=2,
            progress_path=progress_path,
            completed_path=completed_path,
        )
    assert completed_path.exists()
    assert blind_path.read_text(encoding="utf-8") == original_raw


def _run_v2_review_app_script(b_path: str, p_path: str, c_path: str) -> None:
    from pathlib import Path
    from app.human_review import render_v2_app

    render_v2_app(Path(b_path), Path(p_path), Path(c_path))


def test_streamlit_v2_review_mode_apptest_end_to_end(tmp_path: Path) -> None:
    """Verify V2 Streamlit UI rendering, blind controls, persistence, and completion gate."""
    from streamlit.testing.v1 import AppTest

    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    pilot, blind, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    # Keep only 3 items for a fast full completion walkthrough in AppTest.
    blind["items"] = blind["items"][:3]
    blind["sample_size"] = 3

    blind_path = tmp_path / "v2_blind.json"
    progress_path = tmp_path / "v2_progress.json"
    completed_path = tmp_path / "v2_completed.json"
    blind_path.write_text(json.dumps(blind), encoding="utf-8")

    at = AppTest.from_function(
        _run_v2_review_app_script,
        args=(str(blind_path), str(progress_path), str(completed_path)),
    )
    at.run(timeout=15)
    assert not at.exception

    rid0 = blind["items"][0]["review_id"]
    rid1 = blind["items"][1]["review_id"]
    rid2 = blind["items"][2]["review_id"]

    main_md = "\n".join(m.value for m in at.main.markdown)
    assert "Item 1 of 3" in main_md
    assert "How well does this passage support the question?" in main_md
    assert any("Reference evidence criteria" in c.value for c in at.main.caption)
    assert any("View original text" in e.label for e in at.expander)
    assert any("Optional reviewer comments" in e.label for e in at.expander)

    # Radio has 3 mutually exclusive options and NO preselection on unreviewed items.
    radio0 = at.radio(key=f"v2_score_{rid0}")
    assert radio0.value is None
    assert radio0.options == ["2 — Full support", "1 — Partial support", "0 — No support"]

    # Export locked until all items are reviewed.
    locked_btn = at.button(key="v2_sidebar_export_locked")
    assert locked_btn.disabled is True

    # Blank save triggers error and does NOT save or advance.
    at.button(key="v2_nav_save").click().run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    assert not progress_path.exists()

    # Rate Item 1 as 2 (Full support) + comment + Save & Next.
    at.radio(key=f"v2_score_{rid0}").set_value(2).run(timeout=15)
    at.text_area(key=f"v2_notes_{rid0}").set_value("Clearly answers the question.").run(timeout=15)
    at.button(key="v2_nav_save").click().run(timeout=15)
    assert not at.exception
    assert progress_path.exists()
    assert not completed_path.exists()
    assert any("Item 2 of 3" in m.value for m in at.main.markdown)
    assert at.radio(key=f"v2_score_{rid1}").value is None

    # Navigate back with Previous -> Item 1 rating and note are preserved.
    at.button(key="v2_nav_prev").click().run(timeout=15)
    assert not at.exception
    assert any("Item 1 of 3" in m.value for m in at.main.markdown)
    assert at.radio(key=f"v2_score_{rid0}").value == 2
    assert at.text_area(key=f"v2_notes_{rid0}").value == "Clearly answers the question."

    # Return to Item 2, rate as 1 + Flag for review, save.
    at.button(key="v2_nav_save").click().run(timeout=15)
    at.radio(key=f"v2_score_{rid1}").set_value(1).run(timeout=15)
    at.checkbox(key=f"v2_unc_{rid1}").check().run(timeout=15)
    at.button(key="v2_nav_save").click().run(timeout=15)
    assert not at.exception
    assert any("Item 3 of 3" in m.value for m in at.main.markdown)
    assert not completed_path.exists()

    # Rate Item 3 as 0 (No support) -> completes review and unlocks comparison export!
    at.radio(key=f"v2_score_{rid2}").set_value(0).run(timeout=15)
    at.button(key="v2_nav_save").click().run(timeout=15)
    assert not at.exception
    assert completed_path.exists()
    assert at.button(key="v2_sidebar_export_complete").disabled is False

    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    assert [it["human_score"] for it in completed["items"]] == [2, 1, 0]
    assert [it["human_uncertain"] for it in completed["items"]] == [False, True, False]
    assert completed["items"][0]["human_notes"] == "Clearly answers the question."
    assert completed["review_progress"]["by_score"] == {"0": 1, "1": 1, "2": 1}


def test_gemini_sdk_request_config_blindness_and_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify official google-genai SDK call shape, schema, thinking_budget, and .env/API key loading."""
    from types import SimpleNamespace

    # Missing GEMINI_API_KEY (and no .env) must raise an explicit error.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        gemini_api_client(env_path=tmp_path / "missing.env")

    # .env fallback loads GEMINI_API_KEY cleanly without overriding an existing exported env var.
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nexport GEMINI_API_KEY="from-dotenv-value"\nOTHER_VAR=hello\n',
        encoding="utf-8",
    )
    loaded = load_dotenv_if_present(env_file)
    assert "GEMINI_API_KEY" in loaded
    assert "OTHER_VAR" in loaded
    assert os.environ["GEMINI_API_KEY"] == "from-dotenv-value"
    # Existing non-empty env var takes precedence over .env.
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell-export")
    assert "GEMINI_API_KEY" not in load_dotenv_if_present(env_file)
    assert os.environ["GEMINI_API_KEY"] == "from-shell-export"
    monkeypatch.delenv("OTHER_VAR", raising=False)

    captured: dict = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config) -> object:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "score": 2,
                        "rationale": "Passage explicitly supports the claim.",
                        "supporting_evidence": ["explicit supporting facts"],
                    }
                ),
                model_version="gemini-2.5-flash-001",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=210,
                    candidates_token_count=42,
                    thoughts_token_count=0,
                ),
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    parsed, in_tok, out_tok, model_ver = request_v2_gemini_judgment(
        fake_client,
        model=DEFAULT_V2_GEMINI_MODEL,
        system_prompt=V2_JUDGE_SYSTEM_PROMPT,
        user_message="QUESTION:\nTest?\n\nREFERENCE EVIDENCE CRITERIA:\n- main claim\n\nORIGINAL PASSAGE TEXT:\nexplicit supporting facts",
    )
    assert parsed["score"] == 2
    assert in_tok == 210
    assert out_tok == 42
    assert model_ver == "gemini-2.5-flash-001"
    assert captured["model"] == DEFAULT_V2_GEMINI_MODEL
    cfg = captured["config"]
    assert cfg.system_instruction == V2_JUDGE_SYSTEM_PROMPT
    assert cfg.temperature == 0.0
    assert cfg.max_output_tokens == 1024
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == V2_JUDGMENT_JSON_SCHEMA["schema"]
    assert cfg.thinking_config.thinking_level.name == "MINIMAL"

    # Non-retryable 404 model error must fail fast (not retryable).
    from google.genai import errors as genai_errors
    from app.eval_v2 import _is_retryable_provider_error

    err_404 = genai_errors.APIError(404, {"error": {"message": "not found", "status": "NOT_FOUND"}})
    err_429 = genai_errors.APIError(429, {"error": {"message": "rate limit", "status": "RESOURCE_EXHAUSTED"}})
    assert _is_retryable_provider_error(err_404) is False
    assert _is_retryable_provider_error(err_429) is True


def test_gemini_provider_isolation_live_progress_checkpoint_resume_and_retries(
    tmp_path: Path,
) -> None:
    """Verify separate Gemini storage, protected-path guards, live progress, retries, and resume."""
    assert resolve_v2_provider_paths("openai") == {
        "output": DEFAULT_V2_LLM_OUTPUT_PATH,
        "cache": DEFAULT_V2_LLM_CACHE_PATH,
        "report": DEFAULT_V2_REPORT_PATH,
    }
    assert resolve_v2_provider_paths("gemini") == {
        "output": DEFAULT_V2_GEMINI_OUTPUT_PATH,
        "cache": DEFAULT_V2_GEMINI_CACHE_PATH,
        "report": DEFAULT_V2_GEMINI_REPORT_PATH,
    }

    # Gemini must never overwrite GPT-4.1 outputs or human annotations.
    for protected in (
        DEFAULT_V2_LLM_OUTPUT_PATH,
        DEFAULT_V2_LLM_CACHE_PATH,
        DEFAULT_V2_REPORT_PATH,
        DEFAULT_V2_HUMAN_COMPLETED_PATH,
    ):
        with pytest.raises(ValueError, match="Refusing to overwrite protected V2 file"):
            _guard_protected_paths("gemini", protected)

    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    pilot, _, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    cache_path = tmp_path / "llm_judge_cache_gemini.json"
    attempts_by_rid: dict[str, int] = {}
    progress_logs: list[str] = []

    def _flaky_gemini(model: str, sys_p: str, usr_p: str, rid: str):
        # Verify strict experimental controls: no ranks, distances, GPT scores, or human ratings leak!
        assert "original_rank" not in usr_p
        assert "pilot_rank" not in usr_p
        assert "human_score" not in usr_p
        assert "gpt-4.1" not in usr_p
        attempts_by_rid[rid] = attempts_by_rid.get(rid, 0) + 1
        # Item 2 fails permanently on run 1 to test checkpointing & error reporting;
        # Item 1 fails once then succeeds on retry.
        if rid == "v2-0001" and attempts_by_rid[rid] == 1:
            raise ValueError("transient malformed JSON")
        if rid == "v2-0002":
            raise ValueError("simulated quota error")
        if rid.endswith(("1", "4")):
            return (
                {
                    "score": 2,
                    "rationale": "Full support.",
                    "supporting_evidence": ["explicit supporting facts"],
                },
                180,
                35,
            )
        if rid.endswith("5"):
            return (
                {
                    "score": 1,
                    "rationale": "Partial context.",
                    "supporting_evidence": ["partial context"],
                },
                170,
                30,
            )
        return (
            {
                "score": 0,
                "rationale": "Unrelated.",
                "supporting_evidence": [],
            },
            160,
            22,
        )

    out1, stats1 = judge_v2_pilot_dataset(
        pilot,
        provider="gemini",
        cache_path=cache_path,
        max_retries=1,
        retry_base_seconds=0.0,
        judge_fn=_flaky_gemini,
        progress_callback=progress_logs.append,
    )
    assert stats1.provider == "gemini"
    assert stats1.model == DEFAULT_V2_GEMINI_MODEL
    assert stats1.judged_count == 5
    assert stats1.failed_count == 1
    assert len(stats1.errors) == 1
    assert stats1.errors[0][0] == "v2-0002"
    assert "simulated quota error" in stats1.errors[0][1]
    assert attempts_by_rid["v2-0001"] == 2  # retried once and succeeded
    assert attempts_by_rid["v2-0002"] == 2  # initial + 1 retry
    assert out1["provider"] == "gemini"
    assert out1["judge_model"] == DEFAULT_V2_GEMINI_MODEL
    assert out1["prompt_version"] == V2_PROMPT_VERSION
    assert out1["generation_settings"]["temperature"] == 0.0
    assert out1["generation_settings"]["thinking_level"] == "MINIMAL"
    assert any("[1/6] Judging v2-0001" in line and "completed in" in line for line in progress_logs)
    assert any("[2/6] Judging v2-0002" in line and "FAILED" in line for line in progress_logs)

    # Resume from checkpointed cache: only v2-0002 should be called!
    resumed_calls: list[str] = []
    resume_logs: list[str] = []

    def _recovered_gemini(model: str, sys_p: str, usr_p: str, rid: str):
        resumed_calls.append(rid)
        return (
            {
                "score": 1,
                "rationale": "Partial context.",
                "supporting_evidence": ["partial context"],
            },
            175,
            29,
        )

    out2, stats2 = judge_v2_pilot_dataset(
        pilot,
        provider="gemini",
        cache_path=cache_path,
        max_retries=1,
        retry_base_seconds=0.0,
        judge_fn=_recovered_gemini,
        progress_callback=resume_logs.append,
    )
    assert resumed_calls == ["v2-0002"]
    assert stats2.reused_count == 5
    assert stats2.judged_count == 1
    assert stats2.failed_count == 0
    assert out2["item_count"] == 6
    assert any("Reused cached judgment for v2-0001" in line for line in resume_logs)


def test_three_way_comparison_metrics_slices_and_cli(tmp_path: Path) -> None:
    """Verify exact 3-way metrics, extreme disagreements, special slices, nDCG@3, AI-assisted label, and CLI."""
    questions, raw_rows, v1_cal = _synthetic_questions_and_retrieval()
    pilot, blind, _ = build_v2_pilot_datasets(
        questions=questions,
        raw_retrieval_rows=raw_rows,
        v1_calibration=v1_cal,
        per_doc=1,
        top_k=3,
        seed=42,
    )
    q1_id = pilot["questions"][0]["question_id"]
    q2_id = pilot["questions"][1]["question_id"]

    # Carefully engineered 6-item ratings across 2 questions (3 passages each):
    # q1 ranks [1, 2, 3]:
    #   rank 1: Human=2, GPT=2, Gemini=2  (unanimous)
    #   rank 2: Human=0, GPT=2, Gemini=2  (both models agree & differ from human; extreme 0 vs 2!)
    #   rank 3: Human=0, GPT=1, Gemini=2  (all three disagree: {0, 1, 2}; extreme H vs Gem!)
    # q2 ranks [1, 2, 3]:
    #   rank 1: Human=0, GPT=0, Gemini=0  (unanimous; human & GPT all-zero on q2!)
    #   rank 2: Human=0, GPT=0, Gemini=1  (adjacent)
    #   rank 3: Human=0, GPT=0, Gemini=0  (unanimous)
    h_by_q = {q1_id: [2, 0, 0], q2_id: [0, 0, 0]}
    g_by_q = {q1_id: [2, 2, 1], q2_id: [0, 0, 0]}
    m_by_q = {q1_id: [2, 2, 2], q2_id: [0, 1, 0]}

    pilot_by_rid = {it["review_id"]: it for it in pilot["items"]}
    for item in blind["items"]:
        base = pilot_by_rid[item["review_id"]]
        record_v2_human_judgment(
            blind,
            review_id=item["review_id"],
            score=h_by_q[base["question_id"]][base["pilot_rank"] - 1],
            notes=f"Human note {item['review_id']}",
        )

    def _make_llm_payload(provider: str, model: str, scores_by_q: dict[str, list[int]]) -> dict:
        judgments = {}
        for item in pilot["items"]:
            sc = scores_by_q[item["question_id"]][item["pilot_rank"] - 1]
            judgments[item["review_id"]] = {
                "review_id": item["review_id"],
                "question_id": item["question_id"],
                "doc": item["doc"],
                "category": item["category"],
                "chunk_id": item["chunk_id"],
                "pilot_rank": item["pilot_rank"],
                "original_rank": item["original_rank"],
                "score": sc,
                "rationale": f"{model} rated {sc}.",
                "supporting_evidence": ["Passage"] if sc > 0 else [],
            }
        return {
            "pilot_version": "v2-pilot-1.0",
            "provider": provider,
            "judge_model": model,
            "model_version": f"{model}-snapshot",
            "prompt_version": V2_PROMPT_VERSION,
            "generation_settings": {"temperature": 0.0},
            "judgments": judgments,
        }

    gpt_payload = _make_llm_payload("openai", "gpt-4.1", g_by_q)
    gemini_payload = _make_llm_payload("gemini", DEFAULT_V2_GEMINI_MODEL, m_by_q)

    report = compare_v2_three_way(
        pilot_dataset=pilot,
        human_completed=blind,
        gpt_judgments=gpt_payload,
        gemini_judgments=gemini_payload,
    )

    # Human annotations explicitly labeled as AI-assisted.
    assert report["reviewers"]["human_ai_assisted"]["ai_assisted"] is True
    assert "AI-assisted" in report["reviewers"]["human_ai_assisted"]["label"]

    # Check pairwise comparisons: Human vs GPT, Human vs Gemini, GPT vs Gemini.
    hg = report["pairwise_comparisons"]["human_vs_gpt"]
    hm = report["pairwise_comparisons"]["human_vs_gemini"]
    gm = report["pairwise_comparisons"]["gpt_vs_gemini"]

    # Human=[2,0,0,0,0,0], GPT=[2,2,1,0,0,0] -> 4/6 exact, MAE=(0+2+1+0+0+0)/6=0.5, mean_signed=+0.5, 1 extreme
    assert hg["exact_rating_agreement"] == round(4 / 6, 4)
    assert hg["mean_absolute_rating_difference"] == 0.5
    assert hg["directional_grading_bias"]["mean_signed_difference"] == 0.5
    assert hg["directional_grading_bias"]["direction"] == "gpt_higher"
    assert hg["extreme_disagreement_count"] == 1
    assert hg["confusion_matrix_3x3"]["matrix"] == [[3, 1, 1], [0, 0, 0], [0, 0, 1]]

    # Human=[2,0,0,0,0,0], Gemini=[2,2,2,0,1,0] -> 3/6 exact, MAE=(0+2+2+0+1+0)/6=5/6, 2 extreme
    assert hm["exact_rating_agreement"] == 0.5
    assert hm["mean_absolute_rating_difference"] == round(5 / 6, 4)
    assert hm["extreme_disagreement_count"] == 2
    assert hm["directional_grading_bias"]["direction"] == "gemini_higher"

    # GPT=[2,2,1,0,0,0], Gemini=[2,2,2,0,1,0] -> 4/6 exact, MAE=2/6, 0 extreme
    assert gm["exact_rating_agreement"] == round(4 / 6, 4)
    assert gm["mean_absolute_rating_difference"] == round(2 / 6, 4)
    assert gm["extreme_disagreement_count"] == 0
    assert gm["linearly_weighted_cohens_kappa"] == round(
        compute_linearly_weighted_cohens_kappa([2, 2, 1, 0, 0, 0], [2, 2, 2, 0, 1, 0]), 4
    )

    # nDCG@3 across all 3 reviewers with all-zero questions reported separately.
    assert report["ndcg_at_3"]["human_ai_assisted"]["all_zero_questions"] == [q2_id]
    assert report["ndcg_at_3"]["gpt"]["all_zero_questions"] == [q2_id]
    assert report["ndcg_at_3"]["gemini"]["all_zero_questions"] == []
    assert report["ndcg_at_3"]["human_ai_assisted"]["mean_ndcg_at_3_excluding_all_zero"] == 1.0
    assert report["ndcg_at_3"]["gpt"]["mean_ndcg_at_3_excluding_all_zero"] == 1.0

    # Special disagreement slices.
    assert report["special_disagreement_slices"]["models_agree_differ_from_human"]["count"] == 1
    assert report["special_disagreement_slices"]["models_agree_differ_from_human"]["items"][0]["pilot_rank"] == 2
    assert report["special_disagreement_slices"]["all_three_disagree"]["count"] == 1
    assert report["special_disagreement_slices"]["all_three_disagree"]["items"][0]["pilot_rank"] == 3

    # Per-question breakdown.
    assert len(report["per_question_breakdown"]) == 2
    q1_bd = report["per_question_breakdown"][0]
    assert q1_bd["disagreement_counts"]["models_agree_differ_from_human"] == 1
    assert q1_bd["disagreement_counts"]["all_three_disagree"] == 1

    # Console summary includes AI-assisted label and all 3 comparisons.
    rendered = format_v2_three_way_report(report)
    assert "Human (AI-assisted) vs GPT-4.1" in rendered
    assert "Human (AI-assisted) vs Gemini" in rendered
    assert "GPT-4.1 vs Gemini" in rendered

    # End-to-end CLI smoke test for compare --provider gemini and compare-models.
    pilot_file = tmp_path / "pilot.json"
    human_file = tmp_path / "human.json"
    gpt_file = tmp_path / "gpt.json"
    gemini_file = tmp_path / "gemini.json"
    gemini_cal_out = tmp_path / "cal_gemini.json"
    three_way_out = tmp_path / "three_way.json"

    pilot_file.write_text(json.dumps(pilot), encoding="utf-8")
    human_file.write_text(json.dumps(blind), encoding="utf-8")
    gpt_file.write_text(json.dumps(gpt_payload), encoding="utf-8")
    gemini_file.write_text(json.dumps(gemini_payload), encoding="utf-8")

    eval_v2_main(
        [
            "compare",
            "--provider",
            "gemini",
            "--pilot-file",
            str(pilot_file),
            "--human-file",
            str(human_file),
            "--llm-file",
            str(gemini_file),
            "--output",
            str(gemini_cal_out),
            "--overwrite",
        ]
    )
    assert gemini_cal_out.exists()
    cal_data = json.loads(gemini_cal_out.read_text(encoding="utf-8"))
    assert cal_data["provider"] == "gemini"
    assert cal_data["judge_model"] == DEFAULT_V2_GEMINI_MODEL

    eval_v2_main(
        [
            "compare-models",
            "--pilot-file",
            str(pilot_file),
            "--human-file",
            str(human_file),
            "--gpt-file",
            str(gpt_file),
            "--gemini-file",
            str(gemini_file),
            "--output",
            str(three_way_out),
            "--overwrite",
        ]
    )
    assert three_way_out.exists()
    tw_data = json.loads(three_way_out.read_text(encoding="utf-8"))
    assert tw_data["reviewers"]["human_ai_assisted"]["ai_assisted"] is True
    assert tw_data["special_disagreement_slices"]["all_three_disagree"]["count"] == 1

