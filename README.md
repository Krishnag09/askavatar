# AskAvatar

Minimal learning scaffold for a PDF-based retrieval-augmented generation (RAG) service. It includes a health endpoint, PDF text extraction, character-based chunking, and OpenAI embeddings.

## Install

Install Python 3.12 and the project dependencies with `uv`:

```bash
uv sync
```

This creates a local `.venv` with the OpenAI Python SDK and `tiktoken`.

## Run

Start the FastAPI development server:

```bash
uv run uvicorn app.main:app --reload --reload-dir app
```

Limiting reloads to `app/` prevents changes inside `.venv` from restarting the server.

Then check:

- Health: http://127.0.0.1:8000/health
- API docs: http://127.0.0.1:8000/docs

Place source PDFs in `data/`. Generated vector data and other local artifacts belong in `storage/`; both are excluded from Git except for their placeholder files.

## Extract PDF text

Run page-level text extraction for a local PDF with:

```bash
uv run python -m app.ingestion data/Triangle-Area-SAA-Recovery-Manual-Steps-1-9-Version-1.2.2.pdf --output storage/pages.json
```

The reusable `extract_pdf_text` function returns one record per page with the
document name, 1-based page number, extracted text, and a `needs_inspection`
flag. Blank pages remain in the results and are flagged without making any OCR
assumption.

## Chunk saved pages

```bash
uv run python -m app.chunking storage/pages.json --output storage/chunks.json --page 3
```

The command prints the chunk count and minimum, average, and maximum character
lengths. Use `--page` with a 1-based page number to print its chunks, offsets,
lengths, and exact shared text. The preview escapes whitespace such as newlines
so you can see it. Both commands require `--overwrite` to replace existing output.

1. Start at character 0 on each page. By default, take up to 800 characters.
2. Save the original slice and its offsets if it contains any non-whitespace
   text. The end offset is exclusive. The ID is a hash of the document name,
   page number, offsets, and chunk text.
3. Stop when the window reaches the page end, even if that window was blank.
   Otherwise, advance by the chunk size minus the overlap. With the default
   150-character overlap, the next window starts 650 characters later.

Use `--chunk-size` and `--overlap` to change the window. In VS Code, run
**AskAvatar: Extract PDF Text** to save the input, then **AskAvatar: Chunking**.
Set a breakpoint at `passage = text[start:end]` in `app/chunking.py` and watch
`start` and `end` as you continue from one window to the next. Add
`"--overwrite"` to the relevant launch configuration arguments if you want
repeated runs to replace saved output.

## Embed saved chunks

Generate `storage/chunks.json` with the chunking command above. Run these
commands from the repository root.

```bash
# Dry run
uv run python -m app.embeddings storage/chunks.json --batch-size 128 --dry-run

# Embed after setting OPENAI_API_KEY in your shell environment
uv run python -m app.embeddings storage/chunks.json --batch-size 128

# Inspect a saved vector using a chunk_id from the original JSON
uv run python -m app.embeddings storage/chunks.json --inspect --chunk-id 'PASTE_CHUNK_ID_HERE'
```

The dry run estimates tokens and requests without an API key or an embedding
request. On first use, `tiktoken` may download and cache the tokenizer data.
The batch command sends only chunk text. It rejects inputs over 8,192 tokens
and splits requests to stay within the configured chunk count and OpenAI's
limits of 2,048 inputs and 300,000 total tokens per request.
[OpenAI embeddings API reference](https://developers.openai.com/api/reference/resources/embeddings/methods/create)

Output goes to `storage/embeddings.npy` and `storage/embeddings_manifest.json`.
Use `--output-dir` to choose another directory and `--overwrite` to replace
existing outputs. The manifest records the original chunk IDs in matrix row
order, the model, the returned dimension, the source and matrix SHA-256 hashes,
the UTC creation time, and the local normalization flag. Inspection reloads
both files and verifies the hashes, row order, shape, and finite values.
Omit `--chunk-id` to inspect only the matrix summary.

In VS Code, select **AskAvatar: Batch Embed Chunks** and press **F5**. Launch
VS Code from an environment with `OPENAI_API_KEY` set. In
`app/embeddings.py`, break on `client.embeddings.create(...)` to inspect the
texts being submitted, then on `index = item.index` to inspect the response.
Each response index is local to its request. The code first places the vector
at that index within the batch, then copies the batch into its original
slice of the matrix. The chunk ID at that same position in the manifest
identifies the row.

## Compare one chunk with two questions

```bash
uv run python -m app.embeddings storage/chunks.json \
  --chunk-id 'PASTE_CHUNK_ID_HERE' \
  --questions 'How do I get started?' 'How do solar panels work?'
```

This command uses the same OpenAI model and token checks. It shows the chunk
vector and compares it with the two questions using cosine similarity.
Scores are not probabilities. To debug it, use **AskAvatar: Inspect Chunk
Embedding** and enter the chunks path, chunk ID, and both questions.

## Index chunks into local ChromaDB

Store chunks and their embeddings in the local persistent ChromaDB directory
(`chroma_data/`, ignored by Git):

```bash
uv run python -m app.indexing storage/chunks.json
```

The command reuses verified saved embeddings from `storage/` (`embeddings.npy`
and `embeddings_manifest.json`) when their hashes, model, and chunk ID ordering
match `storage/chunks.json`. Otherwise it generates embeddings with
`text-embedding-3-small`. Indexing uses `upsert` with each chunk's stable
`chunk_id`, so running it repeatedly updates records in place without
duplicating them.

## Retrieve top-k chunks

Embed a question with `text-embedding-3-small` and query the `document_chunks`
collection using cosine distance:

```bash
uv run python -m app.retrieval "What are the Three Circles?" --top-k 5
```

Lower cosine distance means a closer match (`0.0` is identical).

## Makefile shortcuts

For portable, repeatable runs across machines, use the root `Makefile`:

```bash
make help
make setup
make check
make test
make index
make retrieve Q="How do you break the addiction shame cycle?" TOP_K=5
```

Any default variable can be overridden on the command line (for example,
`make ingest PDF=data/my.pdf OVERWRITE=--overwrite` or `make pipeline OVERWRITE=--overwrite`).

## Tests & Synthetic Fixtures

`tests/fixtures/` contains a tiny, license-free synthetic 5-page PDF
(`sample_manual.pdf`, generated via `make generate-test-pdf`) and a sample
evaluation question set (`eval_questions.json`). Run the fast offline test
suite with `make test` (or `uv run pytest -v`)—it uses temporary directories
and requires no `OPENAI_API_KEY`.
