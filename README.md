## CLI Scripts

All scripts live under `scripts/` and run as `uv run python scripts/<name>.py`, or via the `Makefile` targets below (`make help` lists them all, each taking `ARGS='...'` for the script's own flags). Postgres must be running first:

```bash
docker compose up -d postgres
```

### Ingest ADRs (`scripts/ingest.py`)

Chunks and embeds every `.md` file in a directory (default `docs/adr`), skipping ADRs already ingested under the same content hash + chunking strategy + embedding model.

```bash
uv run python scripts/ingest.py docs/adr
make ingest ARGS='docs/adr --base-url https://github.com/org/repo/blob/main/adr'
```

### Preview chunking (`scripts/preview_chunking.py`)

Shows how a directory of ADRs would be split into chunks, without touching the database or any embedding provider.

```bash
uv run python scripts/preview_chunking.py docs/adr
make preview-chunking ARGS='docs/adr --max-chars 1200'
```

### Retrieve chunks (`scripts/retrieve.py`)

Embeds a question, retrieves the top-k most similar chunks, and prints them with their similarity score -- useful for eyeballing retrieval quality without invoking the LLM. Takes either a single question or `--questions` to run the whole seed set (`eval/questions.json`), printing a per-question score against each question's `expected_adr_codes`.

```bash
uv run python scripts/retrieve.py "why did we introduce the Organization entity?"
uv run python scripts/retrieve.py --questions
make retrieve ARGS='"why pgvector?"'
```

### Retrieval eval (`scripts/retrieval_eval.py`)

Runs the full seed question set, reports recall@1/recall@3/MRR overall and by language, and saves a CSV named after the exact config that produced it (chunking strategy + embedding model + top-k) under `eval/results/`.

```bash
uv run python scripts/retrieval_eval.py
make retrieval-eval ARGS='--top-k 3'
```

### Answer questions (`scripts/answer.py`)

The full RAG path: retrieves chunks, then asks the configured LLM (`ANTHROPIC_API_KEY` in `.env`) to answer citing only those chunks. Two independent "I don't know" layers apply, since neither alone is reliable -- see `app.application.answer_question` for the eval-backed reasoning:

1. A similarity threshold on the top-1 chunk (`--min-similarity`, default `0.57`): below it, a fixed `"No lo sé."` is returned without ever calling the LLM.
2. The system prompt instructs the LLM to answer "No lo sé" itself when the retrieved context isn't actually enough. This is what has to catch in-domain-sounding questions with no real answer: their top-1 similarity overlaps genuinely answerable questions, so layer 1 can't separate them.

```bash
uv run python scripts/answer.py "why pgvector?"
uv run python scripts/answer.py --questions
make answer ARGS='"why pgvector?"'
```

## Database Migrations (Alembic)

Migrations manage the schema for the `documents`, `chunks`, and `chunk_embeddings` tables (and the `vector` extension) defined in `src/app/models/rag.py`. The DB connection is read from `VECTOR_DB_URL` in `.env`.

Start Postgres before running any command below:

```bash
docker compose up -d postgres
```

### Apply migrations

```bash
uv run alembic upgrade head
```

### Create a new migration

After changing a model in `src/app/models/`, generate a migration from the diff:

```bash
uv run alembic revision --autogenerate -m "describe the change"
```

Always review the generated file in `alembic/versions/` before applying it — autogenerate can miss things like custom types (e.g. it doesn't know how to import `pgvector.sqlalchemy.Vector`) or data-only changes.

For a migration with no model diff to autogenerate from (e.g. raw SQL, extensions, data backfills), create an empty revision and edit it by hand:

```bash
uv run alembic revision -m "describe the change"
```

### Roll back

```bash
uv run alembic downgrade -1   # one step back
uv run alembic downgrade base # all the way back
```

### Inspect state

```bash
uv run alembic current   # revision currently applied to the DB
uv run alembic history   # full migration chain
```
