# social-media-rag

A retrieval-augmented generation system for answering natural-language questions over a corpus of 10,000 social media posts. Because the full dataset exceeds any practical LLM context window, the system selectively retrieves the 20 most relevant posts before each generation call. It is exposed as a stateful, multi-turn chat API with per-session conversation memory.

---

## Architecture Overview

```
posts.json
    │
    ▼
src/ingest.py          normalise → deduplicate → hash → validate
    │
    ├──► SQLite + FTS5  structured store: timestamps, engagement, hashtags,
    │                   full-text index; all 10 000 posts including duplicates
    │
    └──► ChromaDB       dense vector store; unique texts only (deduped by md5 hash)

POST /chat
    │
    ▼
src/agent.py           LangGraph state machine
    │
    ▼
route_query()          classifies question → one of four retrieval paths
    │
    ▼
src/retriever.py       fetches ≤ 20 posts via sql_engagement | sql_temporal
    │                  | hashtag_filter | hybrid (FTS5 + ChromaDB + RRF)
    ▼
no_results_handler     optional fallback: broaden → FTS5-only → give up
    │
    ▼
src/rag.py             format context + route-specific system prompt → Groq LLM
    │
    ▼
answer + sources[]     post_ids cited in the answer
```

Session memory is held in-process (`SESSION_STORE`). Each `/chat` call prepends the last 6 turns of the session to the prompt, enabling coherent multi-turn dialogue ("What hashtags did *those* posts use?").

---

## Tech Stack

| Component | Choice | Rationale |
|---|---|---|
| **LLM** | Groq `llama-3.3-70b-versatile` | Near-instant inference via Groq's LPU hardware; OpenAI-compatible API; strong instruction-following at 70B scale |
| **Agent framework** | LangGraph | Explicit, inspectable state machine with typed nodes and conditional edges; avoids the hidden magic of chain-based frameworks |
| **Vector store** | ChromaDB | Embedded (no separate server), persistent, straightforward Python API; sufficient for 10k-scale collections |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Fast CPU-friendly model; 384-dim embeddings; strong semantic retrieval for short social-media texts |
| **Structured store** | SQLite + FTS5 | Zero-dependency, file-based; FTS5 gives production-grade full-text search with BM25 ranking built in; generated columns make engagement score indexable without application logic |
| **API layer** | FastAPI + uvicorn | Async, typed, auto-generates OpenAPI docs; minimal boilerplate |
| **Validation** | Pydantic v2 | Strict schemas with field validators; catches every data-quality edge case at ingest time rather than at query time |
| **Config** | pydantic-settings | Single `.env`-driven `Settings` singleton; no hardcoded values anywhere in application code |

---

## Quick Start

### Prerequisites

- Python **3.11.9** (the project targets 3.11 specifically; 3.12+ is not tested)
- A [Groq API key](https://console.groq.com)

### Installation

```bash
git clone https://github.com/damian-balinski/social-media-rag
cd social-media-rag

python -m venv .venv

# Linux/Mac:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

### Environment setup

```bash
# Linux/Mac:
cp .env.example .env
# Windows:
copy .env.example .env

# Open .env and set GROQ_API_KEY=your_key_here
# All other defaults are production-ready as-is
```

### Ingest

Populates SQLite (all 10 000 posts) and ChromaDB (unique texts only). Safe to re-run — fully idempotent.

```bash
python -m src.ingest
```
```
Expected output on completion:
INGEST SUMMARY: total=10000, inserted=10000, fts_indexed=N, chroma_indexed=M,
empty_text=A, dup_text=B, bad_timestamp=C, null_engagement=D
```

### Run

```bash
python main.py
# Server starts at http://0.0.0.0:8000
```

Startup logs confirm SQLite version, row count, and ChromaDB collection size. The server refuses to start if any check fails.

### Test

**Health check:**

```bash
# Linux/Mac:
curl -s localhost:8000/health

# Windows (PowerShell):
Invoke-WebRequest -Uri http://localhost:8000/health -UseBasicParsing | Select-Object -ExpandProperty Content
```

**Ask a question:**

```bash
# Linux/Mac:
curl -s -X POST localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","message":"Which posts got the highest engagement and what did they have in common?"}' \
  | python -m json.tool

# Windows (PowerShell):
Invoke-WebRequest -Uri http://localhost:8000/chat -Method POST -ContentType "application/json" -Body '{"session_id":"demo","message":"Which posts got the highest engagement and what did they have in common?"}' -UseBasicParsing | Select-Object -ExpandProperty Content
```

**Interactive API docs:**

Open `http://localhost:8000/docs` for the auto-generated Swagger UI with all three endpoints (`POST /chat`, `GET /health`, `POST /chat/reset`).

---

## Retrieval Strategy

### Why four paths instead of pure vector search?

Social media analytics questions fall into distinct categories that vector similarity handles poorly on its own:

| Question type | Example | Best signal |
|---|---|---|
| **Engagement** | "Which posts went viral?" | Exact numeric sort on `engagement_score` |
| **Temporal** | "What was trending last week?" | Date-range filter on `timestamp` |
| **Hashtag** | "Sentiment around #AI" | Exact tag membership in JSON array |
| **Semantic** | "Discussions about burnout" | Dense vector similarity |

A router (`route_query`) classifies each question using keyword matching and dispatches to the appropriate path. This avoids the common failure mode where a pure-vector system returns semantically similar but temporally or structurally irrelevant posts.

### Why RRF for hybrid retrieval?

The hybrid path (triggered when no specialised path matches) fuses FTS5 (lexical/BM25) and ChromaDB (semantic) results using **Reciprocal Rank Fusion** with `k=60`. RRF is score-scale-agnostic: it combines rank positions rather than raw scores, which avoids the need to normalise across incompatible scoring systems (BM25 vs cosine distance). The constant `k=60` is the standard value from the original RRF paper and smooths rank differences between the two sources.

### Duplicate text handling

Identical text posted across multiple platforms carries real analytic signal (cross-platform virality). SQLite stores all copies; ChromaDB stores each unique text once (keyed by the first-seen `post_id`). At hybrid retrieval time, ChromaDB hits are expanded via a `text_hash` JOIN to recover all SQLite rows sharing the same text, so cross-platform duplicates are not silently dropped from the context.

### Time windows are dataset-relative

Temporal queries compute windows against `MAX(timestamp)` in the dataset, not `datetime.now()`. The dataset is static and historical; wall-clock time would return zero results.

### No-results fallback

If the primary retrieval returns zero posts, the LangGraph `no_results_handler` node tries up to two progressively broader strategies (strip filters → re-run hybrid; then FTS5-only) before invoking the LLM with an explicit "no results" prompt. The LLM is instructed to reply honestly rather than hallucinate.

---

## Known Limitations & Trade-offs

**In-process session memory.** `SESSION_STORE` is a plain Python dict. Memory is lost on restart and cannot be shared across multiple server processes. A production deployment would replace this with Redis or a database-backed store.

**Engagement score weights are hardcoded in DDL.** `likes + (shares × 3) + (comments × 2)` is baked into a SQLite generated column because generated columns cannot reference environment variables. Changing the weights requires a schema migration.

**Single-process embedding.** `SentenceTransformer` is loaded once at module import. Under concurrent load, embedding inference becomes a bottleneck. A production system would use a dedicated embedding service or async batching.

**No authentication.** The API has no auth layer. Any caller can read all sessions or reset any session by guessing a `session_id`.

**FTS5 query construction.** User input is passed to FTS5 `MATCH` after minimal sanitisation. Malformed queries (unmatched quotes, FTS5 operators) can raise `sqlite3.OperationalError`; these are caught and logged but result in empty retrieval rather than a useful error message.

**ChromaDB telemetry noise.** Depending on the installed version, ChromaDB may emit `capture() takes 1 positional argument but 3 were given` warnings to stderr. Set `ANONYMIZED_TELEMETRY=false` in `.env` to suppress them. This does not affect functionality.

---

## What I'd Improve with More Time

- **Persistent session store** — swap `SESSION_STORE` for Redis with TTL-based expiry; add a session listing endpoint for observability.
- **Streaming responses** — use FastAPI `StreamingResponse` + LangChain streaming callbacks so the client sees tokens as they arrive rather than waiting for the full answer.
- **Re-ranking** — add a cross-encoder re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) after the initial retrieval pass to improve precision before the LLM call.
- **Structured citations** — prompt the LLM to return citations in a structured format (JSON array) rather than extracting `post_id` substrings from free text; more reliable `sources[]`.
- **Evaluation harness** — a small golden dataset of question/expected-source pairs to measure retrieval recall and answer quality across code changes.
- **Rate limiting & auth** — API key middleware and per-key rate limiting before any public exposure.
- **Async DB access** — replace synchronous `sqlite3` calls with `aiosqlite` so DB I/O does not block the uvicorn event loop under concurrent requests.
- **Docker Compose setup** — containerise the app with a one-command `docker compose up` that handles ingest, model download, and server startup in the correct order.

---

## Example Conversation

[TO BE ADDED]
