# AskAvatar — AI & Architecture Context

## Architecture

`askavatar` is a minimal, learning-focused Python RAG (Retrieval-Augmented Generation) service managed with `uv`. It intentionally avoids high-level orchestration frameworks (like LangChain) so every stage—extraction, chunking, embedding, vector indexing, and retrieval—is explicit, independently runnable, and easy to inspect.

### End-to-End Data Flow

```text
OFFLINE INDEXING PIPELINE
=========================
Local PDF (data/*.pdf)
   │
   ▼  app/ingestion.py (PyMuPDF)
storage/pages.json              [PageTextRecord: document_name, page_number, text, needs_inspection]
   │
   ▼  app/chunking.py (800-char windows, 150-char overlap, SHA-256 chunk_id)
storage/chunks.json             [ChunkRecord: chunk_id, document_name, page_number, text, start_char, end_char]
   │
   ▼  app/embeddings.py (OpenAI text-embedding-3-small + tiktoken limits)
storage/embeddings.npy          [(N, 1536) float32 matrix]
storage/embeddings_manifest.json[chunk_ids in row order, model, SHA-256 checksums]
   │
   ▼  app/indexing.py + app/vector_store.py (reuses verified saved vectors or embeds via OpenAI)
chroma_data/                    [ChromaDB PersistentClient, collection="document_chunks", cosine distance]


ONLINE RETRIEVAL PIPELINE
=========================
User Question (CLI string / future FastAPI endpoint)
   │
   ▼  app/embeddings.py -> embed_question() (same model: text-embedding-3-small)
Query Vector                    [(1536,) float32 vector]
   │
   ▼  app/retrieval.py -> query_chunks() (ChromaDB cosine distance search)
Top-K Matches                   [RetrievedChunk: chunk_id, text, metadata, distance (lower = closer)]
   │
   ▼  app/answer_generation.py  (placeholder — future grounded LLM synthesis)
Final Grounded Answer
```

### Module Breakdown
- **`app/ingestion.py`**: Extracts text page-by-page from local PDFs using `pymupdf`. Retains blank pages in place and marks them `needs_inspection=True` without assuming OCR.
- **`app/chunking.py`**: Splits non-blank pages into overlapping character windows (default `800` chars, `150` overlap) and computes a deterministic SHA-256 `chunk_id` from `[document_name, page_number, start_char, end_char, text]`.
- **`app/embeddings.py`**: Validates token limits with `tiktoken` (`text-embedding-3-small`, max 8,192 tokens/input, batched within OpenAI's 2,048 inputs & 300k tokens/request limits). Saves vectors atomically to `embeddings.npy` + `embeddings_manifest.json` and exposes `load_chunks`, `load_saved`, `embed_chunks`, `embed_question`, and `format_openai_error`.
- **`app/vector_store.py`**: Single source of truth for local ChromaDB setup. Anchors `chroma_data/` to `Path(__file__).resolve().parent.parent / "chroma_data"` (working-directory independent), sets `embedding_function=None`, and enforces `hnsw:space: cosine` on `document_chunks`.
- **`app/indexing.py`**: Independently runnable CLI (`python -m app.indexing`) that verifies and reuses saved embeddings when hashes/model/ID ordering match `chunks.json` (otherwise calls `embed_chunks`), aligns IDs/embeddings/text/metadata, and writes idempotently via `collection.upsert(...)`.
- **`app/retrieval.py`**: Independently runnable CLI (`python -m app.retrieval`) that verifies the collection is non-empty, embeds the question with `text-embedding-3-small`, queries ChromaDB for top-k nearest vectors, and returns `RetrievedChunk` records.
- **`app/answer_generation.py`**: Minimal placeholder ready for future LLM synthesis using retrieved chunks.
- **`app/main.py` & `app/cli.py`**: FastAPI app scaffold (`/health`) and shared safe JSON file writer (`write_json`).

### Storage & Repository Layout
- **`data/`**: Real user PDFs (gitignored via `*.pdf`, except `.gitkeep`).
- **`storage/`**: Intermediate pipeline artifacts (`pages.json`, `chunks.json`, `embeddings.npy`, `embeddings_manifest.json`; gitignored except `.gitkeep`).
- **`chroma_data/`**: Local persistent ChromaDB SQLite + HNSW vector index (gitignored).
- **`tests/fixtures/`**: Tiny, license-free synthetic 5-page PDF (`sample_manual.pdf`, explicitly unignored via `!tests/fixtures/*.pdf`) and `eval_questions.json` so anyone can run offline tests immediately.

### Key Architectural Invariants

For the planned AA-002 ingestion layer, chunks from PDFs, saved HTML and SRT can share a collection and embedding model. Source, project or expert-library membership determines which authorized chunks a search can consider. Relevance to the question determines their ranking. Preserve each chunk's original source locations for citations, including every contributing block when a chunk spans multiple blocks. Page numbers apply to PDFs. Articles use sections and paragraphs, and transcripts use cue timestamps.

- **Single embedding space**: Document chunks and user questions must always use the same model (`app.embeddings.MODEL_NAME = "text-embedding-3-small"`).
- **No implicit embedder in Chroma**: `embedding_function=None` guarantees Chroma never downloads or silently runs a mismatched local model.
- **Verified vector alignment**: Saved embeddings are reused only when `chunks.json` SHA-256, `embeddings.npy` SHA-256, model name, and exact row-order `chunk_ids` all match.
- **Idempotent indexing**: Stable SHA-256 `chunk_id`s + `collection.upsert(...)` allow safe re-indexing without duplicating records.
- **Reuse & safety**: Reuse existing TypedDicts (`PageTextRecord`, `ChunkRecord`, `RetrievedChunk`) and helpers; never log `OPENAI_API_KEY` or raw provider error bodies; prefer `Makefile` targets (`make help`, `make test`, `make index`, `make retrieve Q="..."`) for portable runs.

---

## Evaluation Strategy (Handling Non-Determinism in RAG & LLMs)

Because LLM outputs are probabilistic, RAG systems are **not** evaluated with brittle `assert answer == "exact string"` checks. Instead, separate deterministic unit tests from retrieval evals and generation evals.

### 1. Separate Unit Tests from Evals
- **Unit Tests (`make test`, `tests/`)**: Fast, offline, 100% deterministic pass/fail checks on code invariants (PDF extraction, blank-page detection, exact chunk overlaps, SHA-256 manifest verification, Chroma `upsert` idempotency, persistence, cosine distance math). Must pass on every change without calling external APIs.
- **Evals (`tests/fixtures/eval_questions.json` and real corpora)**: Hit real embeddings and/or LLMs to produce a **scorecard** (metrics + per-question diagnostics) used to compare changes to chunk size, overlap, `top_k`, embedding models, or prompts.

### 2. Layer 1: Retrieval Evals (Mostly Deterministic)
Retrieval does not generate free-form prose—it ranks chunks using embeddings and cosine distance. Evaluate retrieval independently before blaming the LLM:
- **Hit@k / Recall@k**: Does `expected_page` (or expected chunk/topic) appear in the top `k` returned chunks?
- **MRR (Mean Reciprocal Rank)**: How high is the first relevant chunk ranked (`1.0` for rank 1, `0.5` for rank 2, `0.33` for rank 3)?
- **Distance Separation**: Do in-scope questions yield noticeably lower cosine distances (e.g., `~0.25–0.45`) than `out_of_scope` questions (e.g., `~0.70+`), helping calibrate a future refusal/relevance threshold?
- Include **direct** questions, **paraphrased** questions (synonyms not literally in the PDF to verify semantic matching), and **out_of_scope** questions (`expected_page: null`).

### 3. Layer 2: Generation Evals (Managing LLM Randomness)
When LLM answer generation is added to `app/answer_generation.py`, combine four techniques:
1. **Minimize Sampling Variance**: Run evals with `temperature=0` (and a fixed `seed` when supported) to narrow phrasing drift.
2. **Deterministic Fact & Structure Checks**:
   - Check required key facts, numbers, or units (e.g., `"3 minutes"`, `"2,000 meters"`) rather than exact sentence wording.
   - Prefer structured outputs (e.g., `{answer, cited_pages, is_answerable}`) so citation validity and out-of-scope refusals (`is_answerable: false`) can be asserted deterministically.
3. **LLM-as-a-Judge (Semantic Grading)**:
   - Use a separate grading prompt with simple binary **PASS / FAIL** rubrics (more consistent than 1–10 scales) across two distinct axes:
     - **Groundedness / Faithfulness**: Are all claims in the answer supported strictly by the retrieved chunks? (Catches hallucinations.)
     - **Answer Correctness / Relevance**: Does the answer address the user's question and include the expected facts?
4. **Aggregate Metrics & Multi-Trial Stability**:
   - Track aggregate pass rates across a question set (e.g., Recall@3, Faithfulness %, Refusal Accuracy %) before and after each change rather than treating a single phrasing variation as a hard build failure.
   - For borderline or noisy cases, run multiple trials (e.g., 3–5 runs) and measure consistency/pass rate.
