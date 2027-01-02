# AskAvatar project context

**Handoff snapshot · December 30, 2026**  
Based on the owner's project history, CLI reports and feature backlog. The local application repository was unavailable when this was written. Verify paths, dependencies and current behavior against the checkout.

## Product

AskAvatar helps an expert or consultant turn their own material into a searchable knowledge base. A visitor should be able to ask a natural-language question, receive an answer grounded in the expert's material and follow the citation to the evidence. If the sources cover only part of a question, make that limitation visible.

The immediate engineering goal is to support multiple source formats while preserving a working PDF baseline. The owner values small, measurable experiments and wants to minimize repeated manual grading.

## Where to look

The project started as a Python retrieval-augmented generation pipeline with FastAPI, a CLI and a Streamlit review interface. These are historical starting points for inspection.

| Stage | Reported modules under `app/` | What to trace |
|---|---|---|
| Extraction and chunking | `sources.py`, `ingestion.py`, `chunking.py` | Shared text blocks, PDF/HTML/SRT adapters, boundaries, character offsets and stable IDs |
| Embedding and storage | `embeddings.py`, `indexing.py`, `vector_store.py` | Model, dimensions, upserts, collection and metadata |
| Search and answers | `retrieval.py`, `answer_generation.py` | Candidate selection, ranking, context and citations |
| Entry points | `cli.py`, `main.py` | Actual commands, API and configuration |
| Evaluation | `app.llm_judge`, `app.eval_v2` | Blind review, provider judgments and comparisons |

The early PDF index used PyMuPDF, OpenAI `text-embedding-3-small` (1,536 dimensions) and Chroma cosine search. The historical collection was `document_chunks` under `chroma_data`, with `page_number`, `start_char` and `end_char`. Do not infer the current retrieval algorithm from the configuration name `v3`.

## Recommended next work · AA-002

**In progress · ingestion, chunking, indexing, and retrieval verified offline; grounded answer generation still open.** Support a saved blog post, a book and a video transcript. First trace an existing PDF from extraction to a displayed citation. Reuse any suitable source or chunk types already present. Introduce a small shared representation only where format-specific assumptions leak into the pipeline.

| First supported input | Preserve | Citation example |
|---|---|---|
| Saved HTML blog | Title, canonical URL when supplied, heading and paragraph order | Article title and section |
| Text-based PDF book | Original page and character span, chapter if available | Book title, page 42 |
| Timed SRT transcript | Cue order, time range, speaker when present | Talk title, 03:12–03:39 |

The three formats above are a proposed first slice. Raw video transcription, dynamic web scraping, OCR and EPUB can be scoped separately.

Use one collection for PDF, HTML and SRT chunks in the same search scope. Embed them with the same model and rank them by relevance to the question. Sources in that collection can cover unrelated topics. When a question is scoped to a particular source, project or expert library, restrict retrieval to the authorized sources in that scope.

Keep each source in its original format. The source type determines how to display the citation. PDF citations use pages and character spans, HTML citations use sections and paragraphs, and SRT citations use cue timestamps.

A separate prototype called `AskAvatar_AA002.zip` was prepared outside the repo. Its offline tests checked extraction, locations, span handling and bad subtitles. Application integration and end-to-end answers remain unverified. The prototype is optional. Check for existing work before importing anything.

### Suggested implementation sequence

1. Capture a regression fixture for current PDF text, identifiers and citations. Document how offsets are measured.
2. Normalize inputs into ordered text blocks with a stable source ID, source type, title and typed location. Preserve a mapping from normalized spans to the original source. A chunk spanning several blocks needs every contributing location.
3. Group short paragraphs or transcript cues into coherent chunks within a size budget. Respect headings and source boundaries. Keep embedding, search and answer generation shared.
4. Use an isolated collection for the first mixed-source test. Import the same file twice, update one fact and check that duplicate or stale results do not appear.
5. Ask one question per source with a unique answer. Verify retrieval, answer text and the page, section or timestamp independently. Run a question with no supporting evidence and check the response acknowledges the gap.

**Acceptance** — a customer can add each source and get an answer grounded in a fact from it with a verifiable citation. An extraction-only demo leaves this ticket open.

### Verified AA-002 shared ingestion layer (offline, December 31, 2026)

- **Shared model & adapters** — `app/sources.py` defines `SourceDocument`, ordered `TextBlock`, typed locations (`PdfLocation`, `HtmlLocation`, `SrtLocation`), deterministic content-independent `source_id`, citation formatting, and stdlib adapters for saved HTML (`.html`/`.htm`) and timed SRT (`.srt`). `app/ingestion.py` adapts `extract_pdf_text` into `extract_pdf_source`, exposes unified `extract_source` and `ingest_source` entry points, and preserves existing PDF CLI output and `PageTextRecord` compatibility.
- **Chunking, embeddings, indexing, and retrieval** — `app/chunking.py` adds `chunk_source_document` (preserving PDF pages, HTML sections, SRT pause boundaries, and every contributing location on multi-block chunks) while leaving V1/V2 PDF chunk IDs and offsets intact. `app/embeddings.py`, `app/indexing.py`, and `app/retrieval.py` carry structured `locations`, `citation`, `source_id`, `source_type`, `title`, and `canonical_url` without requiring `page_number` on HTML/SRT chunks, and `index_chunks(..., replace_existing_sources=True)` removes stale chunks for a replaced `source_id`.
- **Offline verification (`uv run pytest -q` · 89 passed)** — synthetic fixtures `tests/fixtures/sample_manual.pdf`, `tests/fixtures/rain-garden.html`, and `tests/fixtures/greenhouse-demo.srt` in `tests/test_multiformat_ingestion.py` verified separately:
  - *Extraction & chunking*: exact PDF page numbers and character spans, HTML title/section/paragraph/canonical URL, SRT cue timestamps/speakers and multi-cue combined locations (`03:12.000`–`03:26.000`, cues 2–3), legacy PDF CLI/V1/V2 regression, empty HTML/SRT handling, and atomic rejection of malformed SRT (cue 2 end `00:03:11,000` before start).
  - *Indexing & retrieval (mocked offline embeddings, temporary Chroma collections)*: exact fact and citation retrieval for all three formats in one mixed collection, repeat import producing no duplicates, fact replacement (`every 18 days` -> `every 24 days`) removing stale chunks without affecting other sources, and zero partial indexing on empty input or malformed SRT.
- **Remaining for full AA-002 acceptance** — `app/answer_generation.py` is still a placeholder; grounded answer generation with citations and explicit gap acknowledgment for unsupported questions remains open. Live `chroma_data/` and saved evaluation reports were not modified.

## Other open work

**AA-001 · Side-by-side PDF review.** Show the original PDF beside the question and evidence, open the cited page and highlight the exact span. Allow surrounding-page inspection while grading only the highlighted passage. Support claims, no evidence, flags, autosave, advance and resume. Preserve the distinction between claim selection and graded passage review.

**Configurable models.** The owner wants a super admin to choose providers per operation. The evaluation CLI has compared OpenAI and Gemini. Verify what exists elsewhere. Proposed next steps are a provider interface and versioned configuration with rollback, then admin controls, cost and latency tracking. Treat embedding migrations separately. No answer-generation winner has been selected.

## Evaluation history

The two test sources were NIST CSF 2.0 and the Triangle Area SAA Recovery Manual, Steps 1–9. These small experiments do not establish performance on other formats. The owner consulted an AI assistant during labeling. Describe these annotations as **AI-assisted** in subsequent reports.

### V1 · Evidence selection

60 question–passage pairs. GPT-4.1 matched the exact label set on 43/60. Against the recorded labels, binary precision was 0.5556, recall 1.0000 and Cohen's kappa 0.5000. Compound labels sometimes forced useful partial evidence into “none.” V1 also derived three classes from claim selections.

### V2 · Direct passage grading

10 questions, five per document, three passages each, retrieval configuration `v3`. The review order was randomized and ranks hidden. Grade each passage on its own using the question and reference criteria.

| Score | Decision rule | Example |
|---|---|---|
| 2 · Full | Enough evidence for the whole answer, including equivalent wording | The white flag means surrender and admitting inability to stop |
| 1 · Partial | Answers a meaningful part while leaving another part unresolved | Defines surrender alone |
| 0 · None | Only topical overlap or wrong scope | Step 7 reading instructions for a Step 6 question |

| Reviewers | Exact matches | Linear weighted kappa | Mean absolute error |
|---|---:|---:|---:|
| AI-assisted vs GPT-4.1 | 17/30 | 0.5063 | 0.4333 |
| AI-assisted vs gemini-3.5-flash-lite | 23/30 | 0.7143 | 0.2667 |
| GPT-4.1 vs Gemini | 19/30 | 0.6090 | 0.3667 |

Gemini is the provisional judge candidate. It matched more recorded ratings but had one 0-versus-2 disagreement. Both models agreed against the annotations four times. All three ratings differed once. These five cases are a small audit set. Use fresh, independently rated examples before making accuracy claims.

| Reviewer | nDCG@3 all-zero questions scored as 0 | Excluding all-zero questions |
|---|---:|---:|
| AI-assisted | 0.8069 | 0.8966 |
| GPT-4.1 | 0.9303 | 0.9303 |
| Gemini | 0.7761 | 0.8623 |

The ideal ordering was computed only over each retrieved trio. A high score can coexist with missing evidence elsewhere in the corpus. Track how often any top-three passage fully answers the question, and whether the combined passages cover every claim. V1 and V2 use different samples and rubrics.

### Reproduce or investigate

Start with installed CLI help and saved results. The comparison command writes a report, so inspect existing output first.

```bash
git status --short --branch
uv run python -m app.eval_v2 --help
uv run python -m app.eval_v2 compare-models --help
```

- V1 report — `storage/eval/human_llm_calibration.json`
- V2 inputs — `storage/eval/v2/human_review_blind.json` and `human_review_annotations.json` in the same directory
- V2 reports — `calibration_report.json`, `calibration_report_gemini.json` and `three_way_comparison_report.json` under `storage/eval/v2/`

**First failure to inspect** — `nist-21` received three zero grades from both Gemini and the AI-assisted reviewer. Confirm the question by ID. Locate the expected passage in the original source, then check extraction, chunk boundaries, indexing, candidate rank and final selection in that order. A missing source span and a poorly ranked span require different fixes.

The pilot also surfaced clipped sentences, table-of-contents matches and near-identical instructions for different numbered steps. Check which strategies v3 already uses before testing sentence-aware chunking, lexical plus vector search or reranking. Compare one change at a time against the same questions.
