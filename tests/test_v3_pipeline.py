"""Offline unit tests for V3 contextual embeddings and neighbor expansion."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from app.chunking import ChunkRecord, chunk_pages_recursive
from app.cli import write_json
from app.contextualization import (
    CONTEXT_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_embedding_text,
    classify_content_type,
    compute_cache_key,
    contextualize_chunks,
    load_cache,
)
from app.embeddings import (
    MANIFEST_NAME,
    TEXT_FIELD_AUTO,
    TEXT_FIELD_EMBEDDING,
    TEXT_FIELD_ORIGINAL,
    embed_chunks_with_usage,
    load_chunks,
    load_saved,
    resolve_text_field,
    save_embeddings,
)
from app.indexing import build_chunk_metadata, index_chunks
from app.retrieval import (
    expand_neighbors_for_matches,
    query_chunks,
    query_chunks_with_expansion,
)
from app.vector_store import (
    COLLECTION_NAME,
    COLLECTION_NAME_V2,
    COLLECTION_NAME_V3,
    get_chunks_collection,
)


def _make_v2_chunks_for_doc(doc_name: str, texts: list[str]) -> list[ChunkRecord]:
    """Create linked V2 chunks across consecutive pages for one document."""
    pages = [
        {
            "document_name": doc_name,
            "page_number": idx,
            "text": text,
            "needs_inspection": False,
            "source_pages": [idx],
            "exact_duplicates": [],
            "removed_exact_duplicates": [],
            "near_duplicates": [],
        }
        for idx, text in enumerate(texts, start=1)
    ]
    return chunk_pages_recursive(pages, chunk_size=800, overlap=0)


def _mock_summary_generator(calls: list[dict]):
    """Build a deterministic offline summary generator recording each call."""

    def _generate(model: str, system_prompt: str, user_message: str, chunk_id: str) -> tuple[str, int, int]:
        calls.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "user_message": user_message,
                "chunk_id": chunk_id,
            }
        )
        return f"Context summary for {chunk_id[:8]} explaining its subject and role.", 120, 45

    return _generate


def test_contextualization_generation_boundaries_and_original_text_preservation(
    tmp_path: Path,
) -> None:
    chunks = _make_v2_chunks_for_doc(
        "guide.pdf",
        [
            "Opening chapter introduces daily routines for recovery.",
            "Middle chapter explains how to recognize triggers early.",
            "Closing chapter summarizes sponsor accountability calls.",
        ],
    )
    snapshot = copy.deepcopy(chunks)
    calls: list[dict] = []
    cache_path = tmp_path / "v3" / "contextual_cache.json"

    enriched, stats = contextualize_chunks(
        chunks,
        model="gpt-4o-mini",
        cache_path=cache_path,
        generator=_mock_summary_generator(calls),
    )

    # Original V2 input records are never mutated.
    assert chunks == snapshot
    assert stats.generated_count == 3
    assert stats.reused_count == 0
    assert stats.failed_count == 0
    assert stats.input_tokens == 360
    assert stats.output_tokens == 135
    assert len(calls) == 3

    # Exact required system prompt is used on every request.
    assert all(call["system_prompt"] == CONTEXT_SYSTEM_PROMPT for call in calls)

    # Boundary handling: first chunk has no previous passage; last chunk has no next passage.
    assert "[None — start of document]" in calls[0]["user_message"]
    assert chunks[1]["text"] in calls[0]["user_message"]
    assert chunks[0]["text"] in calls[1]["user_message"]
    assert chunks[2]["text"] in calls[1]["user_message"]
    assert chunks[1]["text"] in calls[2]["user_message"]
    assert "[None — end of document]" in calls[2]["user_message"]

    # All V2 fields and original text remain intact alongside contextual_summary & embedding_text.
    for original, updated in zip(chunks, enriched, strict=True):
        assert updated["chunk_id"] == original["chunk_id"]
        assert updated["text"] == original["text"]
        assert updated["paragraph_ids"] == original["paragraph_ids"]
        assert updated["source_pages"] == original["source_pages"]
        assert updated["prev_chunk_id"] == original["prev_chunk_id"]
        assert updated["next_chunk_id"] == original["next_chunk_id"]
        assert updated["contextual_summary"].startswith("Context summary for ")
        assert updated["embedding_text"] == build_embedding_text(
            updated["contextual_summary"], original["text"]
        )


def test_contextualization_cache_reuse_and_invalidation(tmp_path: Path) -> None:
    chunks = _make_v2_chunks_for_doc(
        "guide.pdf",
        ["Chunk one text.", "Chunk two text.", "Chunk three text."],
    )
    cache_path = tmp_path / "cache.json"

    # Initial run populates cache.
    calls_1: list[dict] = []
    _, stats_1 = contextualize_chunks(
        chunks,
        model="gpt-4o-mini",
        cache_path=cache_path,
        generator=_mock_summary_generator(calls_1),
    )
    assert stats_1.generated_count == 3
    assert stats_1.reused_count == 0

    # Immediate rerun reuses all 3 summaries with 0 API calls.
    calls_2: list[dict] = []
    _, stats_2 = contextualize_chunks(
        chunks,
        model="gpt-4o-mini",
        cache_path=cache_path,
        generator=_mock_summary_generator(calls_2),
    )
    assert stats_2.generated_count == 0
    assert stats_2.reused_count == 3
    assert len(calls_2) == 0

    # Changing chunk 2's text invalidates chunk 2 AND its immediate neighbors (1 and 3).
    edited_chunks = copy.deepcopy(chunks)
    edited_chunks[1]["text"] = "Chunk two text EDITED."
    calls_3: list[dict] = []
    _, stats_3 = contextualize_chunks(
        edited_chunks,
        model="gpt-4o-mini",
        cache_path=cache_path,
        generator=_mock_summary_generator(calls_3),
    )
    assert stats_3.generated_count == 3
    assert stats_3.reused_count == 0

    # Changing model invalidates all cached entries.
    calls_4: list[dict] = []
    _, stats_4 = contextualize_chunks(
        edited_chunks,
        model="gpt-4.1-mini",
        cache_path=cache_path,
        generator=_mock_summary_generator(calls_4),
    )
    assert stats_4.generated_count == 3

    # Changing prompt_version invalidates cache keys explicitly.
    key_v1 = compute_cache_key(
        current_text="a", prev_text="b", next_text="c", model="gpt-4o-mini", prompt_version="v1"
    )
    key_v2 = compute_cache_key(
        current_text="a", prev_text="b", next_text="c", model="gpt-4o-mini", prompt_version="v2"
    )
    assert key_v1 != key_v2


def test_interrupted_generation_persists_progress_and_resumes(tmp_path: Path) -> None:
    chunks = _make_v2_chunks_for_doc(
        "guide.pdf",
        [f"Passage number {idx} with distinct content." for idx in range(1, 6)],
    )
    cache_path = tmp_path / "resumable_cache.json"
    flaky_id = chunks[2]["chunk_id"]
    first_run_calls: list[str] = []

    def flaky_generator(model: str, system_prompt: str, user_message: str, chunk_id: str):
        first_run_calls.append(chunk_id)
        if chunk_id == flaky_id:
            raise RuntimeError("Simulated transient failure")
        return f"Summary for {chunk_id[:8]}.", 100, 40

    partial_results, partial_stats = contextualize_chunks(
        chunks,
        cache_path=cache_path,
        generator=flaky_generator,
    )

    assert partial_stats.generated_count == 4
    assert partial_stats.failed_count == 1
    assert "contextual_summary" not in partial_results[2]
    assert len(load_cache(cache_path)) == 4

    # Incomplete contextualization MUST be rejected before embedding or V3 indexing.
    with pytest.raises(ValueError, match="Incomplete contextualization"):
        resolve_text_field(partial_results, TEXT_FIELD_AUTO)
    with pytest.raises(ValueError, match="Incomplete contextualization"):
        index_chunks(
            partial_results,
            np.ones((len(partial_results), 4), dtype=np.float32),
            persist_dir=tmp_path / "chroma_reject",
            collection_name=COLLECTION_NAME_V3,
        )

    # Resuming reuses the 4 persisted chunks and generates ONLY the previously failed chunk.
    resume_calls: list[dict] = []
    resumed_results, resumed_stats = contextualize_chunks(
        chunks,
        cache_path=cache_path,
        generator=_mock_summary_generator(resume_calls),
    )
    assert resumed_stats.reused_count == 4
    assert resumed_stats.generated_count == 1
    assert resumed_stats.failed_count == 0
    assert len(resume_calls) == 1
    assert resume_calls[0]["chunk_id"] == flaky_id
    assert resolve_text_field(resumed_results, TEXT_FIELD_AUTO) == TEXT_FIELD_EMBEDDING


def test_v3_embedding_input_selection_and_manifest_text_field_validation(
    tmp_path: Path,
) -> None:
    chunks = _make_v2_chunks_for_doc("guide.pdf", ["Alpha text.", "Beta text."])
    enriched, _ = contextualize_chunks(chunks, generator=_mock_summary_generator([]))

    # V3 auto-selects embedding_text; V2 auto-selects original text.
    assert resolve_text_field(chunks, TEXT_FIELD_AUTO) == TEXT_FIELD_ORIGINAL
    assert resolve_text_field(enriched, TEXT_FIELD_AUTO) == TEXT_FIELD_EMBEDDING

    captured_inputs: list[list[str]] = []

    def fake_request(client, texts: list[str]) -> tuple[np.ndarray, int]:
        captured_inputs.append(list(texts))
        mat = np.eye(len(texts), 4, dtype=np.float32)
        return mat, 50

    with patch("app.embeddings.api_client") as mock_client, patch(
        "app.embeddings.request_embeddings_with_usage", side_effect=fake_request
    ):
        mock_client.return_value.__enter__.return_value = object()
        embed_chunks_with_usage(enriched, text_field=TEXT_FIELD_EMBEDDING)
        embed_chunks_with_usage(chunks, text_field=TEXT_FIELD_ORIGINAL)

    assert captured_inputs[0] == [c["embedding_text"] for c in enriched]
    assert captured_inputs[1] == [c["text"] for c in chunks]

    # Manifest persists text_field and rejects mismatched text_field lookups.
    v3_chunks_path = tmp_path / "chunks_v3.json"
    v3_embed_dir = tmp_path / "storage" / "v3"
    write_json(v3_chunks_path, enriched, source=tmp_path / "src.json", overwrite=True)
    loaded, digest = load_chunks(v3_chunks_path)
    chunk_ids = [c["chunk_id"] for c in loaded]
    matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

    save_embeddings(
        v3_embed_dir,
        v3_chunks_path,
        matrix,
        chunk_ids,
        digest,
        overwrite=False,
        text_field=TEXT_FIELD_EMBEDDING,
    )
    loaded_mat = load_saved(v3_embed_dir, chunk_ids, digest, text_field=TEXT_FIELD_EMBEDDING)
    assert np.allclose(loaded_mat, matrix)

    with pytest.raises(ValueError, match="text_field"):
        load_saved(v3_embed_dir, chunk_ids, digest, text_field=TEXT_FIELD_ORIGINAL)

    # Older V1/V2 manifests lacking text_field remain compatible with TEXT_FIELD_ORIGINAL.
    manifest_path = v3_embed_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["text_field"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert np.allclose(
        load_saved(v3_embed_dir, chunk_ids, digest, text_field=TEXT_FIELD_ORIGINAL),
        matrix,
    )


def test_v3_indexing_stores_original_text_summary_metadata_and_is_idempotent(
    tmp_path: Path,
) -> None:
    chunks = _make_v2_chunks_for_doc("guide.pdf", ["Original chunk one.", "Original chunk two."])
    enriched, _ = contextualize_chunks(chunks, generator=_mock_summary_generator([]))
    vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    chroma_dir = tmp_path / "chroma_v3"

    col1, upserted1 = index_chunks(
        enriched,
        vectors,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V3,
    )
    col2, _ = index_chunks(
        enriched,
        vectors,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V3,
    )
    assert upserted1 == 2
    assert col1.count() == 2
    assert col2.count() == 2
    assert col2.metadata["hnsw:space"] == "cosine"

    stored = col2.get(ids=[enriched[0]["chunk_id"]], include=["documents", "metadatas"])
    # Chroma document MUST be original source text, NOT embedding_text or contextual_summary.
    assert stored["documents"][0] == "Original chunk one."
    assert stored["metadatas"][0]["contextual_summary"] == enriched[0]["contextual_summary"]
    assert stored["metadatas"][0]["next_chunk_id"] == enriched[1]["chunk_id"]

    # V2 metadata without contextual_summary stays unaffected.
    v2_meta = build_chunk_metadata(chunks[0])
    assert "contextual_summary" not in v2_meta


def test_neighbor_expansion_deduplication_window_merging_batching_and_depth(
    tmp_path: Path,
) -> None:
    # Build a 7-chunk chain C0..C6 in one document.
    texts = [f"Chunk {idx} original text for window testing." for idx in range(7)]
    chunks = _make_v2_chunks_for_doc("manual.pdf", texts)
    enriched, _ = contextualize_chunks(chunks, generator=_mock_summary_generator([]))

    # Craft vectors so query [1, 0, 0] directly matches C2 (rank 1) and C4 (rank 2).
    # With expand_neighbors=1:
    #   C2 -> {C1, C2, C3} and C4 -> {C3, C4, C5} -> overlapping at C3!
    #   Must deduplicate C3 and merge into ONE document-ordered window [C1, C2, C3, C4, C5].
    vectors = np.array(
        [
            [0.0, 0.0, 1.0],   # C0
            [0.0, 1.0, 0.0],   # C1
            [1.0, 0.0, 0.0],   # C2 -> direct match rank 1 (dist ~0.0)
            [0.0, 1.0, 0.1],   # C3 (shared neighbor!)
            [0.95, 0.31, 0.0], # C4 -> direct match rank 2
            [0.0, 0.0, -1.0],  # C5
            [-1.0, 0.0, 0.0],  # C6
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chroma_dir = tmp_path / "chroma_expand"

    # Index identically into both V2 and V3 collections to prove independent support.
    index_chunks(chunks, vectors, persist_dir=chroma_dir, collection_name=COLLECTION_NAME_V2)
    index_chunks(enriched, vectors, persist_dir=chroma_dir, collection_name=COLLECTION_NAME_V3)

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    for col_name in (COLLECTION_NAME_V2, COLLECTION_NAME_V3):
        # Depth 1: merges overlapping windows around C2 & C4 into [C1, C2, C3, C4, C5].
        col = get_chunks_collection(chroma_dir, collection_name=col_name)
        direct_matches = query_chunks(query_vec, top_k=2, persist_dir=chroma_dir, collection_name=col_name)

        get_calls: list[list[str]] = []
        original_get = col.get

        def spy_get(*args, **kwargs):
            get_calls.append(list(kwargs.get("ids", [])))
            return original_get(*args, **kwargs)

        with patch.object(col, "get", side_effect=spy_get):
            expanded_d1 = expand_neighbors_for_matches(
                direct_matches, col, expand_neighbors=1, max_context_tokens=3000
            )

        # Batched lookup: strictly 1 Chroma get() call for depth=1.
        assert len(get_calls) == 1
        assert len(expanded_d1["windows"]) == 1
        win = expanded_d1["windows"][0]
        assert [c["chunk_id"] for c in win["chunks"]] == [chunks[i]["chunk_id"] for i in (1, 2, 3, 4, 5)]
        assert expanded_d1["direct_match_count"] == 2
        assert expanded_d1["expanded_neighbor_count"] == 3
        assert expanded_d1["total_chunks"] == 5

        # Direct matches preserve original rank & distance; neighbors are cleanly distinguished.
        by_id = {c["chunk_id"]: c for c in win["chunks"]}
        assert by_id[chunks[2]["chunk_id"]]["is_direct_match"] is True
        assert by_id[chunks[2]["chunk_id"]]["retrieval_rank"] == 1
        assert by_id[chunks[2]["chunk_id"]]["distance"] == pytest.approx(direct_matches[0]["distance"])
        assert by_id[chunks[4]["chunk_id"]]["is_direct_match"] is True
        assert by_id[chunks[4]["chunk_id"]]["retrieval_rank"] == 2
        assert by_id[chunks[3]["chunk_id"]]["is_direct_match"] is False
        assert by_id[chunks[3]["chunk_id"]]["retrieval_rank"] is None
        assert by_id[chunks[3]["chunk_id"]]["distance"] is None

        # Context text contains ONLY original source text, NEVER generated contextual summaries.
        assert "Context summary for" not in win["context_text"]
        assert win["context_text"] == "\n\n".join(texts[1:6])

        # Depth 2 expands out to C0 and C6 as well (2 batched get() calls total).
        expanded_d2 = query_chunks_with_expansion(
            query_vec,
            top_k=2,
            persist_dir=chroma_dir,
            collection_name=col_name,
            expand_neighbors=2,
            max_context_tokens=3000,
        )
        assert [c["chunk_id"] for c in expanded_d2["windows"][0]["chunks"]] == [
            chunks[i]["chunk_id"] for i in range(7)
        ]


def test_neighbor_expansion_enforces_token_budget_and_prioritizes_direct_matches(
    tmp_path: Path,
) -> None:
    # Each chunk is ~25 words (~25-30 tokens).
    texts = [
        f"Chunk {idx} " + " ".join(f"token{idx}_{w}" for w in range(25))
        for idx in range(5)
    ]
    chunks = _make_v2_chunks_for_doc("manual.pdf", texts)
    vectors = np.array(
        [
            [0.0, 1.0, 0.0],  # C0 (neighbor of C1)
            [1.0, 0.0, 0.0],  # C1 -> direct match rank 1
            [0.0, 0.0, 1.0],  # C2 (neighbor of C1 & C3)
            [0.9, 0.4, 0.0],  # C3 -> direct match rank 2
            [-1.0, 0.0, 0.0], # C4 (neighbor of C3)
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chroma_dir = tmp_path / "chroma_budget"
    index_chunks(chunks, vectors, persist_dir=chroma_dir, collection_name=COLLECTION_NAME_V2)

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # First measure exact tokens of 2 direct matches + 1 neighbor via unconstrained run.
    full = query_chunks_with_expansion(
        query_vec,
        top_k=2,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
        expand_neighbors=1,
        max_context_tokens=3000,
    )
    all_chunks = {c["chunk_id"]: c for c in full["windows"][0]["chunks"]}
    c1_tok = all_chunks[chunks[1]["chunk_id"]]["token_count"]
    c3_tok = all_chunks[chunks[3]["chunk_id"]]["token_count"]
    c0_tok = all_chunks[chunks[0]["chunk_id"]]["token_count"]

    # Budget fits both direct matches (C1, C3) plus at most 1 neighbor (C0), NOT all 5 chunks.
    tight_budget = c1_tok + c3_tok + c0_tok
    budgeted = query_chunks_with_expansion(
        query_vec,
        top_k=2,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
        expand_neighbors=1,
        max_context_tokens=tight_budget,
    )

    assert budgeted["total_tokens"] <= tight_budget
    assert budgeted["direct_match_count"] == 2
    assert budgeted["expanded_neighbor_count"] == 1
    selected_ids = {c["chunk_id"] for w in budgeted["windows"] for c in w["chunks"]}
    # Both original matches MUST be prioritized and retained before any neighbor.
    assert chunks[1]["chunk_id"] in selected_ids
    assert chunks[3]["chunk_id"] in selected_ids


def test_neighbor_expansion_never_crosses_document_boundaries(tmp_path: Path) -> None:
    doc_a = _make_v2_chunks_for_doc("doc_a.pdf", ["Doc A chunk 1.", "Doc A chunk 2."])
    doc_b = _make_v2_chunks_for_doc("doc_b.pdf", ["Doc B chunk 1."])

    # Deliberately corrupt Doc A chunk 2's next_chunk_id to point into Doc B to test boundary guard.
    doc_a[1]["next_chunk_id"] = doc_b[0]["chunk_id"]
    all_chunks = [*doc_a, *doc_b]
    vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]], dtype=np.float32)

    chroma_dir = tmp_path / "chroma_boundary"
    index_chunks(all_chunks, vectors, persist_dir=chroma_dir, collection_name=COLLECTION_NAME_V2)

    expanded = query_chunks_with_expansion(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=1,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V2,
        expand_neighbors=2,
        max_context_tokens=3000,
    )

    returned_ids = {c["chunk_id"] for w in expanded["windows"] for c in w["chunks"]}
    assert returned_ids == {doc_a[0]["chunk_id"], doc_a[1]["chunk_id"]}
    assert doc_b[0]["chunk_id"] not in returned_ids


def test_contextualization_cli_dry_run_and_limit(tmp_path: Path) -> None:
    chunks = _make_v2_chunks_for_doc(
        "guide.pdf",
        ["First passage.", "Second passage.", "Third passage."],
    )
    input_path = tmp_path / "chunks_v2.json"
    output_path = tmp_path / "chunks_v3.json"
    cache_path = tmp_path / "cache.json"
    write_json(input_path, chunks, source=tmp_path / "pages.json", overwrite=True)

    dry_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.contextualization",
            str(input_path),
            "--output",
            str(output_path),
            "--cache-path",
            str(cache_path),
            "--limit",
            "2",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert dry_run.returncode == 0, dry_run.stderr
    assert "DRY RUN (no API calls made)" in dry_run.stdout
    assert "Target chunks: 2 / 3" in dry_run.stdout
    assert "Estimated API cost (USD):" in dry_run.stdout
    assert not output_path.exists()
    assert not cache_path.exists()

    # Verify V1 default collection constant & retrieval CLI flags exist.
    help_run = subprocess.run(
        [sys.executable, "-m", "app.retrieval", "--help"],
        capture_output=True,
        text=True,
    )
    assert help_run.returncode == 0
    assert "--expand-neighbors" in help_run.stdout
    assert "--max-context-tokens" in help_run.stdout
    assert "--exclude-front-matter" in help_run.stdout
    assert COLLECTION_NAME == "document_chunks"


def test_v2_prompt_content_type_classification_front_matter_skip_and_filtering(
    tmp_path: Path,
) -> None:
    assert PROMPT_VERSION == "v3"
    assert "Generate a concise contextual description optimized for semantic retrieval of the CURRENT passage." in CONTEXT_SYSTEM_PROMPT
    assert "Prefer 15–40 words, with a maximum of 60." in CONTEXT_SYSTEM_PROMPT

    pages_texts = [
        "Recovery Manual\nSteps 1 - 9\n\nVersion 1.2.2 - 2024",  # p1 -> cover
        "TO\n\nGORDON H., JODY M., and SAM E.",  # p2 -> dedication
        "Foreword\n6\nRetreat Opening\n7\nGetting Started\n8\nStep One\n66",  # p3 -> table_of_contents
        "PART 1\nSEX ADDICTION",  # p4 -> heading
        "Write Step 1 from memory:\n\nDiscuss these responses with your facilitator.",  # p5 -> exercise
        "The addiction shame cycle explains how triggers escalate into compulsive behavior.",  # p6 -> body
    ]
    chunks = _make_v2_chunks_for_doc("manual.pdf", pages_texts)

    expected_types = ["cover", "dedication", "table_of_contents", "heading", "exercise", "body"]
    assert [classify_content_type(c) for c in chunks] == expected_types

    # Numbered worksheet rows (1..6) must NOT be misclassified as table_of_contents.
    worksheet_chunk = copy.deepcopy(chunks[4])
    worksheet_chunk["text"] = "Virtues\n1\n2\n3\n4\n5\n6\nHOW TO COMPLETE THIS WORKSHEET\nList examples."
    assert classify_content_type(worksheet_chunk) == "exercise"

    # Contextualization skips cover, dedication, and table_of_contents (0 API calls for those 3).
    calls: list[dict] = []
    enriched, stats = contextualize_chunks(
        chunks,
        cache_path=tmp_path / "cache.json",
        generator=_mock_summary_generator(calls),
    )

    assert stats.skipped_count == 3
    assert stats.generated_count == 3
    assert stats.failed_count == 0
    assert len(calls) == 3

    for idx in (0, 1, 2):
        assert enriched[idx]["content_type"] == expected_types[idx]
        assert enriched[idx]["contextual_summary"] is None
        assert enriched[idx]["embedding_text"] == chunks[idx]["text"]
    for idx in (3, 4, 5):
        assert enriched[idx]["content_type"] == expected_types[idx]
        assert isinstance(enriched[idx]["contextual_summary"], str) and enriched[idx]["contextual_summary"]
        assert enriched[idx]["embedding_text"] == build_embedding_text(
            enriched[idx]["contextual_summary"], chunks[idx]["text"]
        )

    # Updated V3 validation accepts skipped front matter with original text as embedding_text.
    assert resolve_text_field(enriched, TEXT_FIELD_AUTO) == TEXT_FIELD_EMBEDDING

    # Corrupting a front-matter chunk's embedding_text fails V3 validation.
    bad_front_matter = copy.deepcopy(enriched)
    bad_front_matter[0]["embedding_text"] = "Altered text"
    with pytest.raises(ValueError, match="Incomplete contextualization"):
        resolve_text_field(bad_front_matter, TEXT_FIELD_EMBEDDING)

    # Index into V3 collection: verify content_type stored and front-matter filtering works.
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],    # cover (closest to query [1, 0, 0])
            [0.98, 0.2, 0.0],   # dedication
            [0.95, 0.31, 0.0],  # table_of_contents
            [0.8, 0.6, 0.0],    # heading (adjacent to table_of_contents!)
            [0.6, 0.8, 0.0],    # exercise
            [0.4, 0.9, 0.0],    # body
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chroma_dir = tmp_path / "chroma_filter"

    col, _ = index_chunks(
        enriched,
        vectors,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V3,
    )
    stored_cover = col.get(ids=[enriched[0]["chunk_id"]], include=["metadatas", "documents"])
    assert stored_cover["documents"][0] == enriched[0]["text"]
    assert stored_cover["metadatas"][0]["content_type"] == "cover"
    assert "contextual_summary" not in stored_cover["metadatas"][0]

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Without filter: default behavior returns front-matter cover first.
    unfiltered = query_chunks(
        query_vec, top_k=3, persist_dir=chroma_dir, collection_name=COLLECTION_NAME_V3
    )
    assert unfiltered[0]["metadata"]["content_type"] == "cover"

    # With exclude_front_matter=True: returns ONLY heading, exercise, body.
    filtered = query_chunks(
        query_vec,
        top_k=5,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V3,
        exclude_front_matter=True,
    )
    assert [m["metadata"]["content_type"] for m in filtered] == ["heading", "exercise", "body"]

    # Neighbor expansion with exclude_front_matter=True does NOT pull table_of_contents back in.
    expanded = query_chunks_with_expansion(
        query_vec,
        top_k=1,
        persist_dir=chroma_dir,
        collection_name=COLLECTION_NAME_V3,
        expand_neighbors=1,
        exclude_front_matter=True,
    )
    expanded_types = [c["metadata"]["content_type"] for w in expanded["windows"] for c in w["chunks"]]
    assert "table_of_contents" not in expanded_types
    assert expanded_types == ["heading", "exercise"]

