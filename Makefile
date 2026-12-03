.DEFAULT_GOAL := help

# Pass extra args with ARGS, e.g.:
#   make answer ARGS='"why pgvector?"'
#   make ingest ARGS='docs/adr --max-chars 1500'
RUN := uv run python

.PHONY: help ingest preview-chunking retrieve retrieval-eval answer

help:
	@echo "Targets (all accept ARGS='...' for script flags):"
	@echo "  make ingest           ARGS='docs/adr [--base-url URL] [--max-chars N] [--no-contextual-header]'"
	@echo "  make preview-chunking ARGS='docs/adr [--max-chars N]'"
	@echo "  make retrieve         ARGS='\"question\" | --questions [path] [--top-k N]'"
	@echo "  make retrieval-eval   ARGS='[--questions path] [--output path] [--top-k N]'"
	@echo "  make answer           ARGS='\"question\" | --questions [path] [--min-similarity F]'"
	@echo "Postgres must be running first: docker compose up -d postgres"

ingest:
	$(RUN) scripts/ingest.py $(ARGS)

preview-chunking:
	$(RUN) scripts/preview_chunking.py $(ARGS)

retrieve:
	$(RUN) scripts/retrieve.py $(ARGS)

retrieval-eval:
	$(RUN) scripts/retrieval_eval.py $(ARGS)

answer:
	$(RUN) scripts/answer.py $(ARGS)
