SHELL := /bin/sh
.DEFAULT_GOAL := help

UV ?= uv
PDF ?= $(firstword $(wildcard data/*.pdf))
PAGES ?= storage/pages.json
CLEANED_PAGES ?= storage/pages_cleaned.json
CHUNKS ?= storage/chunks.json
EMBEDDINGS_DIR ?= storage
CHROMA_DIR ?= chroma_data
CHUNK_SIZE ?= 800
OVERLAP ?= 150
BATCH_SIZE ?= 128
TOP_K ?= 5
PAGE ?=
CHUNK_ID ?=
OVERWRITE ?=
Q ?=
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: help setup check test generate-test-pdf serve ingest preprocess chunk embed-dry-run embed inspect-embeddings index retrieve pipeline clean-chroma clean

help: ## Show available targets and configurable variables
	@echo "AskAvatar Makefile"
	@echo ""
	@echo "Targets:"
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Common overrides:"
	@echo "  PDF=<path>           Source PDF (default: first PDF in data/)"
	@echo "  Q=\"...\"              Question for retrieve"
	@echo "  TOP_K=$(TOP_K)              Number of chunks to retrieve"
	@echo "  OVERWRITE=--overwrite Replace existing JSON/embedding outputs"
	@echo "  CHUNK_SIZE=$(CHUNK_SIZE) OVERLAP=$(OVERLAP) BATCH_SIZE=$(BATCH_SIZE)"
	@echo "  CHROMA_DIR=$(CHROMA_DIR) EMBEDDINGS_DIR=$(EMBEDDINGS_DIR)"

setup: ## Install Python dependencies into .venv using uv
	$(UV) sync

check: ## Verify uv, core dependencies, and OPENAI_API_KEY presence (never prints keys)
	@command -v $(UV) >/dev/null 2>&1 || { echo "Error: '$(UV)' not found in PATH. Install uv first."; exit 1; }
	$(UV) run python -c "import chromadb, fastapi, numpy, openai, os, pymupdf, tiktoken; print('Dependencies OK | chromadb:', chromadb.__version__, '| OPENAI_API_KEY:', 'set' if os.environ.get('OPENAI_API_KEY', '').strip() else 'unset')"

test: ## Run fast offline pytest suite against tests/fixtures/
	$(UV) run pytest -v

generate-test-pdf: ## Regenerate synthetic tests/fixtures/sample_manual.pdf
	$(UV) run python tests/fixtures/generate_sample_pdf.py

serve: ## Run the FastAPI development server
	$(UV) run uvicorn app.main:app --reload --reload-dir app --host "$(HOST)" --port "$(PORT)"

ingest: ## Extract page-level text from PDF into storage/pages.json
	@if [ -z "$(PDF)" ]; then \
		echo "Error: No PDF found. Place a PDF in data/ or pass PDF=path/to/file.pdf"; \
		exit 1; \
	fi
	$(UV) run python -m app.ingestion "$(PDF)" --output "$(PAGES)" $(OVERWRITE)

preprocess: ## Clean extracted pages into storage/pages_cleaned.json (optional: PAGE=14)
	@if [ -n "$(PAGE)" ]; then \
		$(UV) run python -m app.preprocessing "$(PAGES)" --output "$(CLEANED_PAGES)" --page "$(PAGE)" $(OVERWRITE); \
	else \
		$(UV) run python -m app.preprocessing "$(PAGES)" --output "$(CLEANED_PAGES)" $(OVERWRITE); \
	fi

chunk: ## Split saved pages into overlapping chunks (optional: PAGE=3)
	@if [ -n "$(PAGE)" ]; then \
		$(UV) run python -m app.chunking "$(PAGES)" --output "$(CHUNKS)" --chunk-size "$(CHUNK_SIZE)" --overlap "$(OVERLAP)" --page "$(PAGE)" $(OVERWRITE); \
	else \
		$(UV) run python -m app.chunking "$(PAGES)" --output "$(CHUNKS)" --chunk-size "$(CHUNK_SIZE)" --overlap "$(OVERLAP)" $(OVERWRITE); \
	fi

embed-dry-run: ## Validate chunks and estimate OpenAI embedding tokens without API calls
	$(UV) run python -m app.embeddings "$(CHUNKS)" --batch-size "$(BATCH_SIZE)" --dry-run

embed: ## Generate and verify saved chunk embeddings in storage/
	$(UV) run python -m app.embeddings "$(CHUNKS)" --output-dir "$(EMBEDDINGS_DIR)" --batch-size "$(BATCH_SIZE)" $(OVERWRITE)

inspect-embeddings: ## Verify and inspect saved embeddings (optional: CHUNK_ID=...)
	@if [ -n "$(CHUNK_ID)" ]; then \
		$(UV) run python -m app.embeddings "$(CHUNKS)" --output-dir "$(EMBEDDINGS_DIR)" --inspect --chunk-id "$(CHUNK_ID)"; \
	else \
		$(UV) run python -m app.embeddings "$(CHUNKS)" --output-dir "$(EMBEDDINGS_DIR)" --inspect; \
	fi

index: ## Upsert chunks and embeddings into local ChromaDB (reuses verified saved embeddings)
	$(UV) run python -m app.indexing "$(CHUNKS)" --embeddings-dir "$(EMBEDDINGS_DIR)" --chroma-dir "$(CHROMA_DIR)" --batch-size "$(BATCH_SIZE)"

retrieve: ## Retrieve top-k chunks for a question (usage: make retrieve Q="...")
	@if [ -z "$(Q)" ]; then \
		echo 'Usage: make retrieve Q="Your question here" [TOP_K=5]'; \
		exit 1; \
	fi
	$(UV) run python -m app.retrieval "$(Q)" --top-k "$(TOP_K)" --chroma-dir "$(CHROMA_DIR)"

pipeline: ingest chunk embed index ## Run ingest -> chunk -> embed -> index end to end

clean-chroma: ## Remove only the local ChromaDB directory
	rm -rf "$(CHROMA_DIR)"

clean: clean-chroma ## Remove generated storage artifacts and chroma_data/ (preserves data/ and .gitkeep)
	rm -f "$(PAGES)" "$(CLEANED_PAGES)" "$(CHUNKS)" "$(EMBEDDINGS_DIR)/embeddings.npy" "$(EMBEDDINGS_DIR)/embeddings_manifest.json"
