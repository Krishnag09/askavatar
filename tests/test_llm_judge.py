"""Offline unit tests for LLM-as-a-Judge, stratified human sampling, and calibration."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from app.evaluation import GROUND_TRUTH_RUBRIC, assemble_judged_rows
from app.llm_judge import (
    JUDGE_PROMPT_VERSION,
    build_judge_user_message,
    build_judgment_json_schema,
    build_stratified_human_sample,
    compare_human_and_llm,
    compute_cohens_kappa,
    judge_blind_dataset,
    load_judge_cache,
    parse_evidence_claim,
    validate_judgment_payload,
    verify_quote_in_chunk,
)


def _sample_blind_dataset() -> dict:
    return {
        "benchmark_version": "v1.1",
        "ground_truth_rubric": GROUND_TRUTH_RUBRIC,
        "summary": {"total_questions": 4, "total_unique_judgments": 6},
        "questions": [
            {
                "id": "manual-02",
                "doc": "manual",
                "category": "direct",
                "question": "What principle underlies the First Step admission?",
                "evidence": {"a": "66 honesty"},
                "rubric_note": None,
                "candidate_count": 2,
                "candidates": [
                    {
                        "review_id": "blind-0001",
                        "chunk_id": "m-c1",
                        "page_number": 66,
                        "source_pages": [66],
                        "text": "The principle behind this admission is honesty.",
                        "supported_labels": [],
                    },
                    {
                        "review_id": "blind-0002",
                        "chunk_id": "m-c2",
                        "page_number": 3,
                        "source_pages": [3],
                        "text": "Introduction To Step 1\n66",
                        "supported_labels": [],
                    },
                ],
            },
            {
                "id": "nist-18",
                "doc": "nist",
                "category": "multi",
                "question": "How do Current and Target Profiles feed a remediation plan?",
                "evidence": {
                    "a": "§3.1 actual versus desired outcomes",
                    "b": "§3.1 analyze gaps and plan actions",
                },
                "rubric_note": None,
                "candidate_count": 2,
                "candidates": [
                    {
                        "review_id": "blind-0003",
                        "chunk_id": "n-c1",
                        "page_number": 11,
                        "source_pages": [11],
                        "text": "Current Profile specifies actual outcomes; Target Profile specifies desired outcomes.",
                        "supported_labels": [],
                    },
                    {
                        "review_id": "blind-0004",
                        "chunk_id": "n-c2",
                        "page_number": 12,
                        "source_pages": [12],
                        "text": "Conduct a gap analysis between Current and Target Profiles and create an action plan.",
                        "supported_labels": [],
                    },
                ],
            },
            {
                "id": "manual-28",
                "doc": "manual",
                "category": "negative",
                "question": "What is the manual's official iOS app bundle ID?",
                "evidence": {},
                "rubric_note": None,
                "candidate_count": 2,
                "candidates": [
                    {
                        "review_id": "blind-0005",
                        "chunk_id": "m-neg-1",
                        "page_number": 10,
                        "source_pages": [10],
                        "text": "Unrelated recovery manual text.",
                        "supported_labels": [],
                    },
                    {
                        "review_id": "blind-0006",
                        "chunk_id": "m-neg-2",
                        "page_number": 11,
                        "source_pages": [11],
                        "text": "Another unrelated manual chunk.",
                        "supported_labels": [],
                    },
                ],
            },
        ],
    }


def test_v2_evidence_claim_parsing_and_quote_verification() -> None:
    assert JUDGE_PROMPT_VERSION == "v2"
    assert parse_evidence_claim("45 dimensions of well-being") == "dimensions of well-being"
    assert parse_evidence_claim("16 change") == "change"
    assert parse_evidence_claim("§3.1 update profile") == "update profile"
    assert parse_evidence_claim("§3.2 Tier 3") == "Tier 3"

    chunk_text = (
        "The principle behind\nthis admission is “honesty”.\n"
        "With the First Step, we overcome self-\nloathing and stop lying."
    )
    # Exact verbatim quote across a PDF line wrap and smart/straight quote normalization is accepted.
    assert verify_quote_in_chunk('principle behind this admission is "honesty".', chunk_text) is True
    # PDF hyphenated line wrap ("self-\nloathing") matches verbatim "self-loathing".
    assert verify_quote_in_chunk("overcome self-loathing and stop lying.", chunk_text) is True
    # Fabricated or paraphrased quote is strictly rejected.
    assert verify_quote_in_chunk("honesty is the main rule here", chunk_text) is False

    # Dynamic JSON schema constrains both supported_labels and supporting_quotes[].label to valid keys.
    schema_multi = build_judgment_json_schema({"b", "a"})
    props = schema_multi["schema"]["properties"]
    assert props["supported_labels"]["items"] == {"type": "string", "enum": ["a", "b"]}
    assert props["supporting_quotes"]["items"]["properties"]["label"] == {
        "type": "string",
        "enum": ["a", "b"],
    }
    assert props["relevance"]["enum"] == ["full", "partial", "none"]

    # Single-evidence questions restrict relevance enum to ["full", "none"] at decode time.
    schema_single = build_judgment_json_schema({"a"})
    assert schema_single["schema"]["properties"]["relevance"]["enum"] == ["full", "none"]

    # Ellipsis-abbreviated quotes are accepted iff every segment appears verbatim in order.
    assert (
        verify_quote_in_chunk(
            'The principle behind ... overcome self-loathing and stop lying.',
            chunk_text,
        )
        is True
    )
    assert (
        verify_quote_in_chunk(
            "overcome self-loathing ... The principle behind",
            chunk_text,
        )
        is False
    )

    # Multiple verified verbatim quotes for the same label are allowed.
    multi_quote_valid = validate_judgment_payload(
        {
            "supported_labels": ["a"],
            "supporting_quotes": [
                {"label": "a", "quote": 'principle behind this admission is "honesty".'},
                {"label": "a", "quote": "overcome self-loathing and stop lying."},
            ],
            "relevance": "full",
            "reasoning": "Two non-contiguous verbatim excerpts support label a.",
        },
        {"a"},
        original_text=chunk_text,
    )
    assert len(multi_quote_valid["supporting_quotes"]) == 2

    valid_full = validate_judgment_payload(
        {
            "supported_labels": ["a"],
            "supporting_quotes": [{"label": "a", "quote": 'principle behind this admission is "honesty".'}],
            "relevance": "full",
            "reasoning": "Explicitly states honesty.",
        },
        {"a"},
        original_text=chunk_text,
    )
    assert valid_full == {
        "supported_labels": ["a"],
        "supporting_quotes": [{"label": "a", "quote": 'principle behind this admission is "honesty".'}],
        "relevance": "full",
        "reasoning": "Explicitly states honesty.",
    }

    valid_partial = validate_judgment_payload(
        {
            "supported_labels": ["a"],
            "supporting_quotes": [{"label": "a", "quote": "The principle behind this admission"}],
            "relevance": "partial",
            "reasoning": "Supports label a only.",
        },
        {"a", "b"},
        original_text=chunk_text,
    )
    assert valid_partial["relevance"] == "partial"

    valid_none = validate_judgment_payload(
        {
            "supported_labels": [],
            "supporting_quotes": [],
            "relevance": "none",
            "reasoning": "Heading only.",
        },
        {"a"},
        original_text=chunk_text,
    )
    assert valid_none["supported_labels"] == []

    # Reject unknown label, hallucinated quote, missing quote, inconsistent relevance, blank reasoning.
    with pytest.raises(ValueError, match="unknown evidence labels"):
        validate_judgment_payload(
            {
                "supported_labels": ["z"],
                "supporting_quotes": [{"label": "z", "quote": "honesty."}],
                "relevance": "full",
                "reasoning": "Bad label.",
            },
            {"a"},
            original_text=chunk_text,
        )
    with pytest.raises(ValueError, match="not found verbatim"):
        validate_judgment_payload(
            {
                "supported_labels": ["a"],
                "supporting_quotes": [{"label": "a", "quote": "fabricated quote not in chunk"}],
                "relevance": "full",
                "reasoning": "Hallucinated quote.",
            },
            {"a"},
            original_text=chunk_text,
        )
    with pytest.raises(ValueError, match="Missing supporting_quotes"):
        validate_judgment_payload(
            {
                "supported_labels": ["a"],
                "supporting_quotes": [],
                "relevance": "full",
                "reasoning": "Forgot quote.",
            },
            {"a"},
            original_text=chunk_text,
        )
    with pytest.raises(ValueError, match="Inconsistent judgment"):
        validate_judgment_payload(
            {
                "supported_labels": ["a"],
                "supporting_quotes": [{"label": "a", "quote": 'admission is "honesty".'}],
                "relevance": "none",
                "reasoning": "Mismatch.",
            },
            {"a"},
            original_text=chunk_text,
        )
    with pytest.raises(ValueError, match="reasoning"):
        validate_judgment_payload(
            {
                "supported_labels": [],
                "supporting_quotes": [],
                "relevance": "none",
                "reasoning": "   ",
            },
            {"a"},
            original_text=chunk_text,
        )


def test_judge_blind_dataset_handles_negatives_caching_retries_and_resumption(
    tmp_path: Path,
) -> None:
    blind = _sample_blind_dataset()
    snapshot = copy.deepcopy(blind)
    cache_path = tmp_path / "judge_cache.json"

    # Seed a legacy v1 cache entry lacking supporting_quotes to confirm automatic invalidation.
    cache_path.write_text(
        '{"blind-0001":{"cache_key":"old-v1","supported_labels":["a"],"relevance":"full","reasoning":"old"}}',
        encoding="utf-8",
    )
    assert load_judge_cache(cache_path) == {}

    # Prompt message strips page/section prefixes & location metadata, keeping pure semantic claims.
    msg = build_judge_user_message(
        blind["questions"][1], blind["questions"][1]["candidates"][0], blind["ground_truth_rubric"]
    )
    assert "EXPECTED EVIDENCE LABELS AND CLAIMS" in msg
    assert 'Label "a": actual versus desired outcomes' in msg
    assert "§3.1" not in msg
    assert "PDF page:" not in msg
    assert "v2+1" not in msg and "v3" not in msg

    attempts: dict[str, int] = {}

    def flaky_judge(model: str, system_prompt: str, user_message: str, review_id: str):
        attempts[review_id] = attempts.get(review_id, 0) + 1
        # Simulate one invalid fabricated-quote response on blind-0001 that succeeds on retry.
        if review_id == "blind-0001" and attempts[review_id] == 1:
            return {
                "supported_labels": ["a"],
                "supporting_quotes": [{"label": "a", "quote": "NOT IN CHUNK"}],
                "relevance": "full",
                "reasoning": "Bad quote.",
            }, 300, 45
        # Simulate persistent failure on blind-0004 during Run 1 to test resumption.
        if review_id == "blind-0004" and attempts[review_id] <= 2:
            raise ValueError("Persistent error on first run")
        mapping = {
            "blind-0001": {
                "supported_labels": ["a"],
                "supporting_quotes": [{"label": "a", "quote": "principle behind this admission is honesty."}],
                "relevance": "full",
                "reasoning": "States honesty.",
            },
            "blind-0002": {
                "supported_labels": [],
                "supporting_quotes": [],
                "relevance": "none",
                "reasoning": "TOC line only.",
            },
            "blind-0003": {
                "supported_labels": ["a"],
                "supporting_quotes": [
                    {"label": "a", "quote": "Current Profile specifies actual outcomes; Target Profile specifies desired outcomes."}
                ],
                "relevance": "partial",
                "reasoning": "States actual vs desired.",
            },
            "blind-0004": {
                "supported_labels": ["b"],
                "supporting_quotes": [
                    {"label": "b", "quote": "Conduct a gap analysis between Current and Target Profiles and create an action plan."}
                ],
                "relevance": "partial",
                "reasoning": "States gap analysis.",
            },
        }
        return mapping[review_id], 300, 45

    judged_1, _, stats_1 = judge_blind_dataset(
        blind,
        model="gpt-4.1",
        cache_path=cache_path,
        max_retries=1,
        retry_base_seconds=0.0,
        judge_fn=flaky_judge,
    )

    assert blind == snapshot  # Never mutates input dataset
    assert stats_1.positive_candidates == 4
    assert stats_1.out_of_scope_candidates == 2
    assert stats_1.out_of_scope_skipped == 2
    assert stats_1.judged_count == 3
    assert stats_1.failed_count == 1
    assert "blind-0005" not in attempts and "blind-0006" not in attempts
    assert len(load_judge_cache(cache_path)) == 3

    # Verify negative candidates received [] and out_of_scope=True without abstained inference.
    neg_cands = judged_1["questions"][2]["candidates"]
    assert all(c["supported_labels"] == [] and c["out_of_scope"] is True for c in neg_cands)

    # Resume Run 2: reuses the 3 cached pairs and calls judge ONLY once for blind-0004.
    resume_calls: list[str] = []

    def resume_judge(model: str, system_prompt: str, user_message: str, review_id: str):
        resume_calls.append(review_id)
        return {
            "supported_labels": ["b"],
            "supporting_quotes": [
                {"label": "b", "quote": "Conduct a gap analysis between Current and Target Profiles and create an action plan."}
            ],
            "relevance": "partial",
            "reasoning": "States gap analysis.",
        }, 310, 40

    judged_2, _, stats_2 = judge_blind_dataset(
        blind,
        model="gpt-4.1",
        cache_path=cache_path,
        max_retries=1,
        retry_base_seconds=0.0,
        judge_fn=resume_judge,
    )
    assert stats_2.reused_count == 3
    assert stats_2.judged_count == 1
    assert stats_2.failed_count == 0
    assert resume_calls == ["blind-0004"]

    # Verify integration with app.evaluation.assemble_judged_rows (no abstained key on negatives!).
    raw_runs = [
        {
            "id": "manual-02",
            "config": "v2",
            "hits": [
                {"chunk_id": "m-c1"},
                {"chunk_id": "m-c2"},
            ],
            "context_chunks": [{"chunk_id": "m-c1"}, {"chunk_id": "m-c2"}],
            "context_tokens": 120,
            "ms": 4.2,
        },
        {
            "id": "manual-28",
            "config": "v2",
            "hits": [{"chunk_id": "m-neg-1"}, {"chunk_id": "m-neg-2"}],
            "context_chunks": [{"chunk_id": "m-neg-1"}],
            "context_tokens": 50,
            "ms": 3.1,
        },
    ]
    assembled = assemble_judged_rows(raw_runs, judged_2)
    assert assembled[0]["hits"] == [["a"], [], [], [], []]
    assert assembled[0]["context"] == ["a"]
    assert assembled[1]["hits"] == [[], [], [], [], []]
    assert assembled[1]["context"] == []
    assert "abstained" not in assembled[1]


def test_stratified_human_sample_isolation_and_calibration_metrics() -> None:
    # Build synthetic judged dataset with 100 positive items across both docs, categories, and classes.
    questions = []
    review_idx = 1
    categories = ("direct", "semantic", "ambiguous", "multi", "scenario")
    for doc in ("manual", "nist"):
        for cat_i, cat in enumerate(categories):
            evidence = {"a": "claim a", "b": "claim b"} if cat == "multi" else {"a": "claim a"}
            cands = []
            for j in range(10):
                if cat == "multi" and j in (0, 1):
                    labels, rel = ["a"], "partial"
                elif j in (2, 3, 4):
                    labels, rel = sorted(evidence.keys()), "full"
                else:
                    labels, rel = [], "none"
                cands.append(
                    {
                        "review_id": f"blind-{review_idx:04d}",
                        "chunk_id": f"{doc}-{cat_i}-{j}",
                        "page_number": j + 1,
                        "source_pages": [j + 1],
                        "text": f"Original chunk text {review_idx}.",
                        "supported_labels": labels,
                        "llm_relevance": rel,
                        "llm_reasoning": f"LLM rationale {review_idx}.",
                    }
                )
                review_idx += 1
            questions.append(
                {
                    "id": f"{doc}-{cat_i + 1:02d}",
                    "doc": doc,
                    "category": cat,
                    "question": f"Sample {doc} {cat} question?",
                    "evidence": evidence,
                    "rubric_note": None,
                    "candidate_count": len(cands),
                    "candidates": cands,
                }
            )

    judged = {
        "benchmark_version": "v1.1",
        "ground_truth_rubric": GROUND_TRUTH_RUBRIC,
        "judge_metadata": {"model": "gpt-4.1"},
        "questions": questions,
    }

    excluded_ids = ["blind-0001", "blind-0002", "blind-0051", "blind-0052"]
    human_sheet, key_sheet = build_stratified_human_sample(
        judged, sample_size=60, seed=42, exclude_review_ids=excluded_ids
    )
    assert human_sheet["sample_size"] == 60
    assert key_sheet["sample_size"] == 60
    assert key_sheet["strata_summary"]["by_doc"] == {"manual": 30, "nist": 30}
    assert set(key_sheet["strata_summary"]["by_category"].keys()) == set(categories)
    assert all(key_sheet["strata_summary"]["by_llm_relevance"][cls] > 0 for cls in ("full", "partial", "none"))
    sampled_ids = {item["review_id"] for item in human_sheet["items"]}
    assert sampled_ids.isdisjoint(set(excluded_ids))

    # Strict independence: human sheet contains ZERO LLM predictions or reasoning.
    for item in human_sheet["items"]:
        assert "llm_supported_labels" not in item
        assert "llm_relevance" not in item
        assert "llm_reasoning" not in item
        assert item["human_supported_labels"] == []
        assert item["human_relevance"] == ""

    # Analytical verification of Cohen's Kappa and Precision/Recall/F1.
    # 10 items: TP=4, FP=1, FN=1, TN=4 -> agreement=0.8, P=0.8, R=0.8, F1=0.8, p_e=0.5, kappa=0.6
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    assert compute_cohens_kappa(y_true, y_pred, labels=(0, 1)) == pytest.approx(0.6)

    # Populate human annotations matching LLM on 58/60 items and disagreeing on 2 items.
    annotated = copy.deepcopy(human_sheet)
    for idx, item in enumerate(annotated["items"]):
        llm = key_sheet["judgments"][item["review_id"]]
        if idx < 58:
            item["human_supported_labels"] = list(llm["llm_supported_labels"])
            item["human_relevance"] = llm["llm_relevance"]
        else:
            # Flip binary decision on 2 items.
            if llm["llm_supported_labels"]:
                item["human_supported_labels"] = []
                item["human_relevance"] = "none"
            else:
                item["human_supported_labels"] = ["a"]
                item["human_relevance"] = "full" if len(item["evidence"]) == 1 else "partial"

    calibration = compare_human_and_llm(annotated, key_sheet)
    assert calibration["sample_size"] == 60
    assert calibration["disagreement_count"] == 2
    assert calibration["overall"]["exact_label_agreement"] == pytest.approx(58 / 60, abs=1e-4)
    assert calibration["overall"]["binary_relevance"]["cohens_kappa"] > 0.90
    assert set(calibration["by_doc"].keys()) == {"manual", "nist"}
