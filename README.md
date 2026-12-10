# Provenance

![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-enabled-4169E1)

A small RAG service that answers questions about the architecture decisions of a real project ([Bitácora Digital's ADRs](https://github.com/raytorresch/bitacora-architecture)) and **cites the ADR section each claim comes from**. When the ADRs don't contain the answer, it says so instead of guessing.

I built it to learn the full LLM-integration path end to end (ingestion, embeddings, vector search, prompting, evaluation, serving), not to win a benchmark. The corpus is deliberately tiny, 12 ADRs, 49 chunks, so the interesting part is **how the system is built and measured**, not retrieval tuning. See [Why RAG on 12 documents?](#why-rag-on-12-documents).

## Example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How does the system guarantee data integrity and ordering when the mobile app syncs asynchronously and out of order?"}'
```

```jsonc
{
  "answer": "Each sync attempt is wrapped in a SyncSession with a manifest of expected UUIDs ... [1]. Assets go through a three-state machine (ORPHAN, PENDING_BINARY, AVAILABLE) ... [1]. If a job's parent record is missing, it is released back to the queue with a retry limit ... [8] ...",
  "below_similarity_threshold": false,
  "coverage": "full",
  "cited_chunks": [
    { "id": 1,"adr_code": "ADR-0010", "heading_path": "... > CONTEXT",  "similarity": 0.704 }
    // ...
  ],
  "failure": null
}
```

Out-of-domain questions ("How do I configure a Kubernetes HPA?") are rejected before the LLM is ever called. In-domain questions the ADRs don't answer ("How long is the Firebase idToken valid?") get `"I don't know"` with `coverage: "none"`.

## How it works

```
ADR .md files
   │  ingest: split by heading (≤1500 chars) + contextual header → embed
   ▼
Postgres + pgvector  (documents → chunks → chunk_embeddings)
   │
question ──embed──► top-k cosine search ──► layer 1: similarity threshold
                                               │ below → "I don't know" (no LLM call)
                                               ▼
                                     prompt: numbered fragments in <context>
                                               │
                                               ▼
                                     LLM → {"answer", "cited": [ids], "coverage"}
                                               │
                                     parse + validate (cited ⊆ retrieved ids)
                                               ▼
                                     answer + resolved cited chunks
```

**Ingestion.** Each ADR is split on headings; chunks over 1500 characters are split further. Every chunk gets a contextual header (ADR code and heading path) before embedding. Ingestion is idempotent: the key is `(adr_code, content_hash, chunking_strategy, embedding_model)`, so re-running it is a no-op, and changing the chunking strategy or the embedding model adds new rows instead of overwriting old ones.

**Retrieval.** `gemini-embedding-001` (3072 dimensions, via an OpenAI-compatible endpoint) and pgvector cosine distance. At 49 chunks an exact scan is enough, so there is no ANN index. Searches filter by embedding model and chunking strategy, so results from different configurations never mix.

**Generation.** The retrieved fragments are numbered `[1]..[N]` inside a `<context>` block, and the model must return JSON: `answer` (with `[n]` markers), `cited` (the ids it used) and `coverage` (`full` / `partial` / `none`). Citations are never trusted on the model's word: the code checks that every cited id is one of the retrieved chunks, and flags a `coverage: none` answer that still lists citations as a contract violation. Chunk text and the question have `<` and `>` escaped so a fragment can't close the `<context>` block, and the system prompt says everything inside the tags is data, not instructions.

**Two layers of "I don't know".** (1) A similarity threshold on the top-1 chunk (default `0.57`) rejects obviously off-topic questions without calling the LLM. (2) The prompt tells the model to answer `none` when the fragments don't contain the answer. Layer 2 exists because layer 1 cannot do that job: in my eval, hard negatives (in-domain-sounding questions with no answer) scored 0.56–0.68 top-1 similarity, overlapping answerable questions (0.64–0.82).

## Architecture

Hexagonal (ports and adapters). The domain and application layers know nothing about Postgres, Gemini or Anthropic.

```
src/app/
  domain/        entities, chunking, ports (Protocols): EmbeddingProviderPort,
                 ChunkSearchPort, SaveDocumentPort, LLMPort, DocumentExtractorPort
  application/   use cases: IngestAdrUseCase, RetrieveChunksUseCase,
                 AnswerQuestionUseCase; prompt building; response parsing/validation
  adapters/
    inbound/     FastAPI routes, MCP server (same use case, different transport)
    outbound/    embeddings, LLM (Anthropic), persistence (SQLAlchemy + pgvector),
                 markdown extractor
  schemas/       Pydantic request/response models for the FastAPI routes
  bootstrap.py   the single place where use cases are wired to adapters
```

- **Ports are `typing.Protocol`s.** Swapping the embedding provider or the LLM means writing one adapter. The embedding adapter already talks to any OpenAI-compatible endpoint, so a local model (e.g. LM Studio) is a config change.
- **An architecture test** (AST-based) fails the build if domain or application code imports an SDK.
- **`bootstrap.py` exists because wiring drifted.** When each script built its own embedder and chunking config, retrieval could silently point at a different configuration than ingestion used.
- **Prompt building, response parsing and citation validation are pure functions**, so they are tested without a database or a network.

## What I measured

27 questions (`eval/questions.json`): direct, paraphrased, multi-ADR, out-of-domain, and hard negatives, in Spanish and English. The ADRs are in English; cross-lingual retrieval works. Generation results are 3 runs per question (the SDK version I used has no `temperature`, so runs aren't deterministic).

| What | Result |
|---|---|
| Retrieval, 15 answerable questions (k=5) | recall@1 0.87, recall@3 0.93, recall@5 1.00, MRR 0.92 |
| False refusals on answerable questions | 0 of 45 runs (k=5 and k=8) |
| Citation integrity | 0 out-of-range citation ids across 162 runs |
| Answer language matches question language | 1 of 6 → 80 of 81 runs after moving the system prompt to English |
| Truncated or empty answers | 4 of 27 questions at `max_tokens=1024` → 0 of 162 runs at 4096 |
| Multi-ADR questions answered with `coverage: full` | 0 of 9 runs at k=5 → 4 of 9 at k=8 |
| Hard negatives ending in refusal | 18/30 runs (k=5), 24/30 (k=8) — see below |

What the numbers taught me:

- **Reasoning tokens ate the output budget.** Multi-ADR questions were cut off mid-sentence or returned empty. The response had a `thinking` block before the text block, and ~1,050 output tokens in total, just over my 1,024 limit. The adapter now raises a typed `LLMTruncatedError` when generation stops at `max_tokens`, and the use case reports `failure: truncated | empty | malformed` instead of a generic error. Multi-ADR answers cost a median of ~1,700 output tokens vs ~280 for direct questions.
- **The prompt's language mattered more than its instructions.** With a Spanish system prompt, the model answered English questions in Spanish even though a rule said not to. An English prompt with the language rule repeated fixed it. (Language is checked with a cheap accent-character heuristic, so treat that figure as approximate.)
- **Raising `k` helped multi-document questions without hurting the rest.** One ADR can fill most of the top-k slots, pushing out the chunk that holds the other half of the answer. `coverage` is the model's own judgement, so "full" is self-reported, not verified.
- **A threshold alone can't separate "sounds in-domain" from "answerable".** That is why layer 2 exists.
- **Label ambiguity is a finding, not noise.** Two questions overlapped adjacent ADRs; I re-labelled one as `respuesta_parcial_esperada` rather than force it into a bad category.

**Not measured:** the hard negatives that were *not* refused (6–12 runs depending on `k`) came back as `coverage: partial`. A partial answer that says "the ADR mentions X but not Y" is the desired behaviour, but I have not graded each one for invented facts. [TODO: add "X of N invented something" after reading them, or leave this line.]

## Why RAG on 12 documents?

Honestly: the whole corpus is under 20k characters and would fit in a single prompt, so RAG isn't *necessary* here. I chose this corpus because it's real, small enough to evaluate by hand, and open source. The pipeline, ports, evaluation and failure handling are the same ones a corpus 1,000× larger would need; the parts that would change at scale are listed below.

## Decisions I made on purpose

- **No chunk-size or retrieval tuning** beyond choosing `k`. With 49 chunks, a top-10 is 20% of the corpus; fine-tuning precision there would be fitting noise.
- **Citation ids, not copied heading paths.** The model copies a small integer it can see, which makes validation a set check instead of fuzzy text matching.
- **`failure` is reported in a 200 response**, not a 5xx: the request was handled and the outcome is modeled. The trade-off is that a client that only checks the status code can miss it.
- **No fine-tuning, agents, auth or multi-tenancy.** Out of scope.

## Known limits

- The layer-1 "I don't know" message is a fixed Spanish string, so an English question rejected by the threshold still gets a Spanish answer.
- `DEFAULT_MIN_SIMILARITY = 0.57` was picked from one eval run, not tuned.
- A new database engine and LLM client are created per request; in production they would be created once at startup.
- No timeout on the LLM client, no authentication, no rate limiting. Every request costs money, so don't expose it publicly as is.
- `answer.py`'s language check is a heuristic; the eval has 27 questions × 3 runs, which is enough to see regressions, not to claim precision.
- At scale I'd revisit: ANN index (HNSW, with `halfvec` for 3072 dimensions), reranking, per-document caps or MMR, hybrid (BM25 + vector) search.

## Quick start

```bash
cp .env.example .env            # set VECTOR_DB_URL, embedding and Anthropic keys
docker compose up -d postgres
uv sync
uv run alembic upgrade head
uv run python scripts/ingest.py docs/adr
uv run uvicorn app.main:create_app --factory --app-dir src --reload
uv run pytest                   # integration tests need the database running
```

---

# Reference

## CLI scripts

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

## MCP server

`src/app/adapters/inbound/mcp/` exposes the same `ask` capability as `POST /api/v1/ask` over [MCP](https://modelcontextprotocol.io/) (stdio transport) instead of HTTP -- same `AnswerQuestionUseCase`, same `AskRequest`/`AskResponse`/`CitedChunk` schemas, nothing about question-answering reimplemented. It's a second, undecorated way in, for MCP clients (Claude Code, the MCP Inspector, etc.) rather than a second feature.

Try it in the [MCP Inspector](https://github.com/modelcontextprotocol/inspector) first:

```bash
uv run mcp dev src/app/main.py:mcp_server
```

Run it standalone (what an MCP client actually launches):

```bash
uv run mcp run src/app/main.py:mcp_server
```

Register it with Claude Code so this session (or any Claude Code session) can call the `ask` tool directly:

```bash
claude mcp add provenance -- uv run --directory /absolute/path/to/provenance mcp run src/app/main.py:mcp_server
claude mcp list   # confirm it shows as connected
```

`--directory` matters: `claude mcp add` records the command as-is and launches it from whatever directory Claude Code's own process happens to be in, not this project's root -- `uv run --directory` cds there first, so `uv` resolves `pyproject.toml`/the venv and the `src/app/main.py` path correctly regardless. `Settings` then reads `.env` relative to that same directory, same as every other `uv run` command in this README. A newly added server only connects on the *next* session start (`claude mcp add` just writes config; it doesn't hot-reload an already-running session).

## Database Migrations (Alembic)

Migrations manage the schema for the `documents`, `chunks`, and `chunk_embeddings` tables (and the `vector` extension) defined in `src/app/adapters/outbound/persistence/models/rag.py`. The DB connection is read from `VECTOR_DB_URL` in `.env`.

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

### Cost and latency

Model: `claude-haiku-5-5` $0.10/M input, $0.50/M output tokens (source: https://platform.claude.com/docs/en/about-claude/pricing, retrieved 2026-12-07).

| Type | N | LLM calls | Median latency (ms) | p95 latency (ms) | Median input tok | Median output tok | Cost/100 input | Cost/100 output | Cost/100 total |
|---|---|---|---|---|---|---|---|---|---|
| directa | 18 | 18 | 1951.0 | 2985.1 | 2861 | 298 | $0.0286 | $0.0149 | $0.0435 |
| multi_adr | 9 | 9 | 7370.5 | 10253.2 | 3104 | 1437 | $0.0310 | $0.0718 | $0.1029 |
| negativa_dificil | 27 | 24 | 1196.4 | 1662.7 | 2600 | 123 | $0.0231 | $0.0055 | $0.0286 |
| parafraseada | 18 | 18 | 3468.6 | 6616.7 | 2630 | 640 | $0.0263 | $0.0320 | $0.0583 |
| respuesta_parcial_esperada | 3 | 3 | 4946.6 | 5784.0 | 2236 | 923 | $0.0224 | $0.0461 | $0.0685 |
| sin_respuesta | 6 | 0 | 209.7 | 252.6 | n/a | n/a | $0.0000 | $0.0000 | $0.0000 |