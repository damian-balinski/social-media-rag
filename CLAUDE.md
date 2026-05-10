# CLAUDE.md — Social Media RAG System

> **Purpose of this file**
> Single source of truth for Claude Code during implementation of `social-media-rag`.
> Read top-to-bottom before writing any code. Every design decision is fixed here;
> do not improvise alternatives. If anything in the codebase contradicts this file,
> this file wins.

---

## A) Project Overview & Architecture

### What we are building

A retrieval-augmented chat system that answers natural-language questions over **10,000 social media posts** stored in `data/posts.json`. The dataset is too large to fit in an LLM context window, so the system performs **selective retrieval** (`TOP_K=20`) before each LLM call.

The system is exposed as a multi-turn chat API powered by:

- **SQLite + FTS5** as the primary structured store (timestamps, engagement, hashtags, full-text index).
- **ChromaDB + sentence-transformers (`all-MiniLM-L6-v2`)** as the dense vector store for semantic retrieval.
- **LangGraph** state machine for the agent loop, with explicit nodes for routing, retrieval, no-results fallback, and answer generation.
- **Groq (`llama-3.3-70b-versatile`, OpenAI-compatible)** as the LLM backend.
- **FastAPI** for HTTP exposure with per-`session_id` conversation memory.

### High-level data flow

```
posts.json
    │
    ▼
ingest.py ── normalises, deduplicates, hashes, validates
    │
    ├───► SQLite (posts, posts_fts)
    └───► ChromaDB (unique-text-only embeddings)

POST /chat
    │
    ▼
agent.py (LangGraph)
    │
    ▼
route_query() ──► sql_engagement | sql_temporal | hashtag_filter | hybrid
    │
    ▼
retriever.py (TOP_K=20) ──► no_results_handler? ──► broaden / FTS-only / give up
    │
    ▼
rag.py (system prompt + context)
    │
    ▼
Groq LLM ──► answer + sources[post_id]
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `src/config.py` | All env-driven settings via `pydantic-settings`. Single source of configuration. |
| `src/schemas.py` | Pydantic v2 models for raw JSON, normalised post, retrieval result, API I/O. |
| `src/ingest.py` | Idempotent pipeline: JSON → SQLite + FTS5 + ChromaDB. Logs data quality issues. |
| `src/retriever.py` | `route_query`, four retrieval paths, RRF fusion, no-results fallback. |
| `src/rag.py` | Prompt templates, context formatting, Groq call, source extraction. |
| `src/agent.py` | LangGraph state machine, per-session conversation memory. |
| `main.py` | FastAPI app, endpoints, startup checks. |

---

## B) Tech Stack & Versions

**Runtime: Python 3.11.9** (do not target 3.12+).

`requirements.txt` — pin exact versions:

```
pydantic==2.9.2
pydantic-settings==2.6.1
fastapi==0.115.5
uvicorn[standard]==0.32.1
python-dotenv==1.0.1

langchain==0.3.7
langchain-core==0.3.21
langchain-groq==0.2.1
langgraph==0.2.50
groq==0.13.0

chromadb==0.5.20
sentence-transformers==3.3.1

# stdlib used: sqlite3, hashlib, json, logging, re, uuid, datetime
```

**SQLite** must be the system build that ships with Python 3.11.9 and supports FTS5. Verify with `sqlite3.sqlite_version >= '3.35'` and `SELECT fts5(?)` smoke test on startup.

---

## C) SQLite Schema

Database file: `db/posts.db`. All DDL is run by `ingest.py` and is idempotent (`CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`).

### `posts` table

```sql
CREATE TABLE IF NOT EXISTS posts (
    post_id            TEXT PRIMARY KEY,
    timestamp          TEXT,                    -- ISO-8601 UTC, NULL if unparsable
    platform           TEXT NOT NULL,           -- normalised: "Twitter", "Reddit", ...
    author_handle      TEXT,                    -- nullable
    text               TEXT,                    -- NULL if empty/whitespace-only
    text_hash          TEXT,                    -- md5(text.strip().lower()), NULL if text NULL
    is_text_duplicate  INTEGER NOT NULL DEFAULT 0,  -- 0/1
    hashtags           TEXT NOT NULL DEFAULT '[]',  -- JSON array, lowercase, e.g. '["#ai","#llm"]'
    hashtags_joined    TEXT NOT NULL DEFAULT '',    -- space-separated lowercase, for FTS5
    likes              INTEGER NOT NULL DEFAULT 0,
    shares             INTEGER NOT NULL DEFAULT 0,
    comments           INTEGER NOT NULL DEFAULT 0,
    engagement_present INTEGER NOT NULL DEFAULT 0,  -- 0 if engagement was NULL in source
    engagement_score   INTEGER GENERATED ALWAYS AS
                       (likes + (shares * 3) + (comments * 2)) STORED
);
```

### Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_posts_timestamp        ON posts(timestamp);
CREATE INDEX IF NOT EXISTS idx_posts_platform         ON posts(platform);
CREATE INDEX IF NOT EXISTS idx_posts_engagement_score ON posts(engagement_score DESC);
CREATE INDEX IF NOT EXISTS idx_posts_text_hash        ON posts(text_hash);
CREATE INDEX IF NOT EXISTS idx_posts_platform_ts      ON posts(platform, timestamp);
```

### FTS5 virtual table

```sql
CREATE VIRTUAL TABLE IF NOT EXISTS posts_fts USING fts5(
    post_id UNINDEXED,
    text,
    hashtags_joined,
    tokenize = 'unicode61'
);
```

Populated only for posts where `text IS NOT NULL`. `hashtags_joined` is a denormalised
helper field (e.g. `"#ai #llm #generativeai"`) — the JSON `hashtags` column on `posts`
remains the source of truth.

### Notes

- All `INSERT`s use `INSERT OR REPLACE INTO posts ...` to keep ingestion idempotent.
- `posts_fts` is rebuilt on each ingest by `DELETE FROM posts_fts;` then bulk-inserting from `posts` where `text IS NOT NULL` (cheap; ~10k rows).
- Engagement score weights (`likes + 3*shares + 2*comments`) are intentionally hardcoded in DDL because SQLite generated columns cannot read environment variables. This is a deliberate design choice; document it in the README.

---

## D) Pydantic Schemas

`src/schemas.py` — Pydantic v2, strict, with validators handling every edge case from the data analysis.

```python
from __future__ import annotations
from datetime import datetime, timezone
from hashlib import md5
from typing import Optional
import logging
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Raw input — mirrors posts.json structure, lenient
# ──────────────────────────────────────────────────────────────────────────────

class RawEngagement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    likes: int = 0
    shares: int = 0
    comments: int = 0


class RawPost(BaseModel):
    """Mirror of one record in posts.json. Lenient — accepts dirty input."""
    model_config = ConfigDict(extra="ignore")

    post_id: str
    timestamp: Optional[str] = None
    platform: str
    author_handle: Optional[str] = None
    text: Optional[str] = None
    hashtags: list[str] = Field(default_factory=list)
    engagement: Optional[RawEngagement] = None


# ──────────────────────────────────────────────────────────────────────────────
# Normalised post — what we actually store in SQLite
# ──────────────────────────────────────────────────────────────────────────────

class NormalisedPost(BaseModel):
    model_config = ConfigDict(extra="forbid")

    post_id: str
    timestamp: Optional[datetime] = None        # tz-aware UTC, or None
    platform: str                                # Title-cased
    author_handle: Optional[str] = None
    text: Optional[str] = None                   # None if empty/whitespace-only
    text_hash: Optional[str] = None              # md5 of stripped lowercase text
    is_text_duplicate: bool = False
    hashtags: list[str] = Field(default_factory=list)   # lowercase, "#"-prefixed
    hashtags_joined: str = ""                    # for FTS5
    likes: int = 0
    shares: int = 0
    comments: int = 0
    engagement_present: bool = False             # False if source engagement was null

    # ── validators ────────────────────────────────────────────────────────────

    @field_validator("platform", mode="before")
    @classmethod
    def _normalise_platform(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("platform missing")
        return v.strip().title()

    @field_validator("hashtags", mode="before")
    @classmethod
    def _normalise_hashtags(cls, v) -> list[str]:
        if v is None:
            return []
        out: list[str] = []
        for tag in v:
            if not isinstance(tag, str):
                continue
            t = tag.strip().lower()
            if not t:
                continue
            if not t.startswith("#"):
                t = "#" + t
            out.append(t)
        # de-duplicate, preserve order
        seen: set[str] = set()
        result: list[str] = []
        for t in out:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result


# ──────────────────────────────────────────────────────────────────────────────
# Pure helper functions (used by ingest.py, not validators)
# ──────────────────────────────────────────────────────────────────────────────

def parse_timestamp(raw: Optional[str]) -> Optional[datetime]:
    """Parse '2024-08-18T20:57:00' (tz-naive) → tz-aware UTC. None on failure."""
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        logger.warning("Unparsable timestamp: %r", raw)
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def normalise_text(raw: Optional[str]) -> Optional[str]:
    """Empty / whitespace-only text → None."""
    if raw is None:
        return None
    if not raw.strip():
        return None
    return raw


def compute_text_hash(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    return md5(text.strip().lower().encode("utf-8")).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# Retrieval & API I/O
# ──────────────────────────────────────────────────────────────────────────────

class RetrievedPost(BaseModel):
    post_id: str
    timestamp: Optional[datetime]
    platform: str
    author_handle: Optional[str]
    text: Optional[str]
    hashtags: list[str]
    likes: int
    shares: int
    comments: int
    engagement_score: int
    score: float = 0.0           # retrieval score (RRF, FTS5 rank, or 1.0 for SQL paths)
    source: str = "sql"          # "fts5" | "vector" | "hybrid" | "sql"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]           # post_ids


class ResetRequest(BaseModel):
    session_id: str


class ResetResponse(BaseModel):
    session_id: str
    reset: bool = True
```

### Edge case → validator mapping

| Edge case | Where handled |
|---|---|
| Missing `author_handle` | `Optional[str] = None` on both `RawPost` and `NormalisedPost`. |
| Empty / whitespace `text` | `normalise_text()` helper, called in ingest. |
| Duplicate text | `compute_text_hash()` + `is_text_duplicate` flag (set in ingest). |
| Malformed timestamp | `parse_timestamp()` returns `None` and logs a WARNING. |
| `engagement: null` | `RawPost.engagement: Optional[RawEngagement]`; `engagement_present` set in ingest. |
| Platform case variation | `_normalise_platform` validator → `.strip().title()`. No enum. |
| Hashtag normalisation | `_normalise_hashtags` validator → lowercase, `#`-prefixed, deduped. |

---

## E) Query Routing Strategy

### Decision diagram

```mermaid
flowchart TD
    Q[User question] --> L[lowercase q]
    L --> E{contains engagement keyword?<br/>engagement, likes, popular,<br/>viral, highest, top, most}
    E -- yes --> SE[sql_engagement]
    E -- no --> H{contains #hashtag<br/>or word 'hashtag'?}
    H -- yes --> HF[hashtag_filter]
    H -- no --> T{temporal keyword?<br/>trending, last week,<br/>yesterday, recent, latest, today<br/>OR platform mentioned?}
    T -- yes --> ST[sql_temporal]
    T -- no --> HY[hybrid<br/>FTS5 + ChromaDB + RRF]
```

### Reference implementation

This is the canonical implementation. Place it in `src/retriever.py`. Do not change keyword sets or platform set without updating this file.

```python
import re
from typing import Optional

KNOWN_PLATFORMS: set[str] = {
    "twitter", "instagram", "reddit", "facebook", "linkedin", "tiktok",
}

ENGAGEMENT_KW: set[str] = {
    "engagement", "likes", "popular", "viral", "highest", "top", "most",
}

TEMPORAL_KW: set[str] = {
    "trending", "last week", "yesterday", "recent", "latest", "today",
}

HASHTAG_PATTERN: re.Pattern = re.compile(r"#\w+")


def platform_mentioned(question: str) -> Optional[str]:
    """Return Title-cased platform name if any KNOWN_PLATFORMS appears in question."""
    q = question.lower()
    for p in KNOWN_PLATFORMS:
        if p in q:
            return p.title()
    return None


def route_query(question: str) -> str:
    """Return one of: 'sql_engagement', 'hashtag_filter', 'sql_temporal', 'hybrid'."""
    q = question.lower()
    if any(k in q for k in ENGAGEMENT_KW):
        return "sql_engagement"
    if HASHTAG_PATTERN.search(question) or "hashtag" in q:
        return "hashtag_filter"
    if any(k in q for k in TEMPORAL_KW) or platform_mentioned(question) is not None:
        return "sql_temporal"
    return "hybrid"
```

### Routing for example questions

| Question | Route | Why |
|---|---|---|
| *What topics were trending on Twitter last week?* | `sql_temporal` | matches `trending`, `last week`, `twitter` |
| *Which posts got the highest engagement and what did they have in common?* | `sql_engagement` | matches `highest`, `engagement` |
| *Summarise the sentiment around #AI posts in the dataset.* | `hashtag_filter` | matches `#AI` regex |

---

## F) LangGraph Agent Flow

### State diagram

```mermaid
stateDiagram-v2
    [*] --> route
    route --> retrieve : route_query() result
    retrieve --> check_results
    check_results --> generate : results found
    check_results --> no_results_handler : empty
    no_results_handler --> retrieve_broad : attempt 1 done<br/>(strip time filters)
    retrieve_broad --> check_results_broad
    check_results_broad --> generate : results found
    check_results_broad --> retrieve_fts_only : empty
    retrieve_fts_only --> check_results_fts
    check_results_fts --> generate : results found
    check_results_fts --> generate_no_context : still empty
    generate --> [*]
    generate_no_context --> [*]
```

### Agent state

```python
from typing import TypedDict, Optional
from src.schemas import RetrievedPost

class AgentState(TypedDict):
    session_id: str
    question: str
    history: list[dict]              # [{"role": "user"|"assistant", "content": str}, ...]
    route: Optional[str]
    retrieved: list[RetrievedPost]
    fallback_attempt: int            # 0 = initial, 1 = broad, 2 = fts_only
    answer: Optional[str]
    sources: list[str]
```

### Nodes

| Node | Responsibility |
|---|---|
| `route` | Calls `route_query(question)`, sets `state["route"]`. |
| `retrieve` | Dispatches on `route`, sets `state["retrieved"]`. |
| `check_results` | Conditional edge: empty → `no_results_handler`, else → `generate`. |
| `no_results_handler` | Increments `fallback_attempt`, decides next retrieval mode. |
| `retrieve_broad` | Re-run retrieval with time filters stripped, broadened query. |
| `retrieve_fts_only` | FTS5-only retrieval (most tolerant). |
| `generate` | Calls `rag.generate_answer(question, retrieved, history)`. |
| `generate_no_context` | Calls LLM with system message *"No posts found matching this query in the dataset."* |

Multi-turn: per `session_id`, store the running `history` in an in-memory dict
(`SESSION_STORE: dict[str, list[dict]]`). On each `/chat` call, prepend the last
*N* turns (configurable: `MAX_HISTORY_TURNS`) to the prompt.

---

## G) Hybrid Retrieval Strategy

All retrieval functions live in `src/retriever.py`. All return `list[RetrievedPost]` of length ≤ `TOP_K`. All read SQLite via a single shared connection helper; never hardcode the DB path (use `settings.db_path`).

### G.1 `sql_engagement`

Triggered by: engagement keywords.

```sql
SELECT *
FROM posts
ORDER BY COALESCE(engagement_score, 0) DESC, post_id ASC
LIMIT :top_k;
```

The system prompt for the LLM step (set in `rag.py`):

> *"Identify common patterns in hashtags, platforms, topics and tone across these high-engagement posts."*

### G.2 `sql_temporal`

Triggered by: temporal keywords or platform mentions.

**Critical:** Time windows are computed **relative to `MAX(timestamp)` in the dataset**, not `datetime.now()`. The dataset is static and historical; using wall-clock would return zero results.

```python
def dataset_max_timestamp(conn) -> datetime:
    row = conn.execute(
        "SELECT MAX(timestamp) FROM posts WHERE timestamp IS NOT NULL"
    ).fetchone()
    return parse_timestamp(row[0])  # tz-aware UTC
```

Time-window parsing rules (apply in this order, first match wins):

| Phrase in question | Window |
|---|---|
| `"today"` | `[max_ts.date(), max_ts]` |
| `"yesterday"` | `[max_ts.date() - 1d, max_ts.date())` |
| `"last week"`, `"this week"`, `"recent"`, `"latest"`, `"trending"` | `[max_ts - 7d, max_ts]` |
| `"last month"` | `[max_ts - 30d, max_ts]` |
| ISO date `YYYY-MM-DD` literal in question | exact day match |
| no phrase but platform present | `[max_ts - 7d, max_ts]` (default window) |

Query:

```sql
SELECT *
FROM posts
WHERE timestamp IS NOT NULL
  AND timestamp >= :start
  AND timestamp <= :end
  AND (:platform IS NULL OR platform = :platform)
ORDER BY COALESCE(engagement_score, 0) DESC
LIMIT :top_k;
```

Posts with `timestamp IS NULL` are always excluded from temporal queries.

### G.3 `hashtag_filter`

Triggered by: `#xxx` regex hit or the literal word `"hashtag"`.

Extract all hashtags from the question (`re.findall(r"#\w+", question)`), lowercase them, then:

```sql
SELECT p.*
FROM posts p, json_each(p.hashtags) je
WHERE je.value IN (:tag1, :tag2, ...)
GROUP BY p.post_id
ORDER BY COALESCE(p.engagement_score, 0) DESC
LIMIT :top_k;
```
Implementation note: generate IN placeholders dynamically:
```python
placeholders = ",".join("?" * len(tags))
query = f"... WHERE je.value IN ({placeholders}) ..."
conn.execute(query, tags)
```

If no `#xxx` is in the question but the word `"hashtag"` is, fall back to FTS5 over `hashtags_joined`:

```sql
SELECT post_id FROM posts_fts
WHERE posts_fts MATCH :fts_query
LIMIT :top_k;
```

For `#AI`-style questions, the LLM step also asks for *sentiment* across the returned posts (set this in the system prompt branch when the question contains `"sentiment"`).

### G.4 `hybrid` — RRF fusion

Triggered when no specialised path matches. Combines FTS5 (lexical) + ChromaDB (semantic) via Reciprocal Rank Fusion.

```python
RRF_K: int = 60   # standard smoothing constant — do not tune

def hybrid_retrieve(question: str, top_k: int) -> list[RetrievedPost]:
    # 1. FTS5
    fts_rows = conn.execute(
        "SELECT post_id, rank FROM posts_fts WHERE posts_fts MATCH ? "
        "ORDER BY rank LIMIT ?",
        (fts_query_from(question), top_k * 2),
    ).fetchall()
    # 2. ChromaDB
    chroma = collection.query(
        query_embeddings=[embed(question)],
        n_results=top_k * 2,
    )
    chroma_ids = chroma["ids"][0]

    # 3. assign 1-based ranks per source
    fts_rank   = {pid: i + 1 for i, (pid, _) in enumerate(fts_rows)}
    chroma_rank = {pid: i + 1 for i, pid in enumerate(chroma_ids)}

    # 4. compute RRF score over union of post_ids
    all_ids = set(fts_rank) | set(chroma_rank)
    scored: dict[str, float] = {}
    for pid in all_ids:
        s = 0.0
        if pid in fts_rank:
            s += 1.0 / (RRF_K + fts_rank[pid])
        if pid in chroma_rank:
            s += 1.0 / (RRF_K + chroma_rank[pid])
        scored[pid] = s

    # 5. dedupe is implicit (set), 6. sort, 7. fetch
    top_ids = sorted(scored, key=scored.get, reverse=True)[:top_k]
    return fetch_posts_by_ids(top_ids, scores=scored, source="hybrid")
```

ChromaDB's vector search may surface a unique-text doc whose `text_hash` is shared by multiple SQLite rows; see Section H for the SQL JOIN expansion.

---

## H) Duplicate Text Strategy

Identical text on different platforms / authors carries real analytic signal (cross-platform virality), so **SQLite stores all duplicates**. Embeddings are expensive and meaningless for duplicates, so **ChromaDB stores each text once**.

### Ingest-time logic

```python
seen_hashes: set[str] = set()

for raw in raw_posts:
    norm = normalise(raw)                       # NormalisedPost
    norm.text_hash = compute_text_hash(norm.text)

    if norm.text_hash and norm.text_hash in seen_hashes:
        norm.is_text_duplicate = True
        # → SQLite INSERT yes, ChromaDB skip
    else:
        norm.is_text_duplicate = False
        if norm.text_hash:
            seen_hashes.add(norm.text_hash)
        # → SQLite INSERT yes, ChromaDB upsert with id = post_id, metadata = {"text_hash": ...}

    insert_into_sqlite(norm)
```

ChromaDB document `id` is the `post_id` of the *first-seen* record for that hash;
metadata includes `text_hash` so we can expand at retrieval time.

### Retrieval-time JOIN

When `hybrid` returns ChromaDB hits, expand each unique hit to all SQLite rows
sharing the same `text_hash` so cross-platform duplicates are not lost:

```sql
SELECT p.*
FROM posts p
WHERE p.text_hash IN (
    SELECT text_hash FROM posts WHERE post_id IN (:chroma_hits)
);
```

Then re-rank the expanded set by RRF score (inheriting the score of the canonical
hit) and take `TOP_K`. This keeps the contract: at most `TOP_K` posts to the LLM,
but cross-platform signal is preserved.

---

## I) No-Results Fallback Strategy

Implemented as a dedicated LangGraph node `no_results_handler`. Maximum of **2 fallback attempts** beyond the initial retrieval. Gated by `FALLBACK_EXPAND_SEARCH=true`.

| Attempt | Strategy | What it does |
|---|---|---|
| 0 (initial) | normal | Route + filters as decided by `route_query`. |
| 1 (broad) | strip time filters, widen | Drop temporal `WHERE`, drop platform filter, double `top_k*2`, re-run `hybrid` regardless of original route. |
| 2 (fts_only) | FTS5 only | `MATCH` on `text` + `hashtags_joined`, no vector, no SQL filters. |
| Give up | no context | LLM is invoked with system message: *"No posts found matching this query in the dataset."* and instructed to reply: *"I couldn't find any posts about X in the dataset."* — never hallucinate. |

Implementation note: `state["fallback_attempt"]` increments inside `no_results_handler`; the conditional edge from `check_results` reads this counter to decide which branch to take next. After attempt 2, the next conditional routes to `generate_no_context`.

---

## J) Engagement Score Definition

Single formula, hardcoded in DDL:

```
engagement_score = likes + (shares * 3) + (comments * 2)
```

- Stored as `GENERATED ALWAYS ... STORED` so it's indexable.
- Rationale: shares > comments > likes in virality signal; weights chosen for clarity, not statistical optimality. Document this in `README.md`.
- Cannot be configured via `.env` because SQLite generated columns can't read env vars at DDL time. Treat as an architectural constant.
- `NULL` engagement at source → all three counters stored as `0` via `COALESCE` at INSERT → `engagement_score = 0`. The `engagement_present` boolean preserves the "data was missing" signal for downstream analytics.

System prompt for `sql_engagement` route (in `rag.py`):

> *"You are analysing the highest-engagement posts in the dataset. Identify common patterns in hashtags, platforms, topics, and tone. Cite post_ids in your answer."*

---

## K) `.env` Variables Reference

Every value below must be loaded via `Settings` in `src/config.py`. **No hardcoded values anywhere else.** Provide `.env.example` with placeholders.

```dotenv
# ─── LLM ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TEMPERATURE=0.2
GROQ_MAX_TOKENS=1024

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH=./data/posts.json
DB_PATH=./db/posts.db
CHROMA_PATH=./db/chroma

# ─── Retrieval ────────────────────────────────────────────────────────────────
TOP_K=20
RRF_K=60
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_COLLECTION=posts

# ─── Fallback behaviour ───────────────────────────────────────────────────────
FALLBACK_EXPAND_SEARCH=true
MAX_FALLBACK_ATTEMPTS=2

# ─── Conversation ─────────────────────────────────────────────────────────────
MAX_HISTORY_TURNS=6

# ─── API ──────────────────────────────────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL=INFO
DATA_QUALITY_LOG=./db/data_quality.log
```

`src/config.py` skeleton:

```python
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 1024

    data_path: Path = Path("./data/posts.json")
    db_path: Path = Path("./db/posts.db")
    chroma_path: Path = Path("./db/chroma")

    top_k: int = 20
    rrf_k: int = 60
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_collection: str = "posts"

    fallback_expand_search: bool = True
    max_fallback_attempts: int = 2

    max_history_turns: int = 6

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    log_level: str = "INFO"
    data_quality_log: Path = Path("./db/data_quality.log")


settings = Settings()  # singleton — import from elsewhere
```

---

## L) Implementation Steps

Six sequential stages. **One stage = one file = one commit.** Do not jump ahead. Each stage must run cleanly before the next is started.

### Stage 1 — `src/config.py` + `src/schemas.py`
- **Depends on:** nothing
- **Scope:** `Settings` class; all Pydantic models from Section D; helper functions `parse_timestamp`, `normalise_text`, `compute_text_hash`.
- **Done when:** `python -c "from src.config import settings; from src.schemas import NormalisedPost; print(settings.top_k)"` runs without error.

### Stage 2 — `src/ingest.py`
- **Depends on:** Stage 1
- **Scope:** SQLite DDL (Section C), FTS5 setup, ChromaDB seeding with dedup by `text_hash`, idempotent pipeline, data-quality logging (Section O).
- **Done when:** `python -m src.ingest` is idempotent: running twice produces the same row counts; logs report exactly the same data-quality stats; `SELECT COUNT(*) FROM posts` ≈ 10 000; ChromaDB count = unique non-empty texts.

### Stage 3 — `src/retriever.py`
- **Depends on:** Stage 2
- **Scope:** `route_query()`, `platform_mentioned()`, all four retrieval paths (Section G), RRF fusion with `k=60`, dataset-relative time-window parsing, no-results detection (the orchestration of fallback lives in Stage 5).
- **Done when:** unit-style smoke calls return `≤ TOP_K` `RetrievedPost` items for each example question.

### Stage 4 — `src/rag.py`
- **Depends on:** Stage 3
- **Scope:** `langchain_groq.ChatGroq` client wired from `settings`; system-prompt templates per route (engagement / hashtag-sentiment / temporal / hybrid / no-context); `format_context(posts: list[RetrievedPost]) -> str`; `generate_answer(question, retrieved, history) -> tuple[str, list[str]]` returning answer + source post_ids.
- **Done when:** `generate_answer` returns a non-empty string and a sources list whose ids all exist in SQLite.

### Stage 5 — `src/agent.py`
- **Depends on:** Stage 4
- **Scope:** LangGraph state machine per Section F, in-memory `SESSION_STORE: dict[str, list[dict]]`, multi-turn context built from last `MAX_HISTORY_TURNS` turns, `no_results_handler` orchestration with `fallback_attempt` counter.
- **Done when:** Two consecutive calls with the same `session_id` show the second answer using context from the first (e.g. resolves "those posts" to the previous turn's results).

### Stage 6 — `main.py`
- **Depends on:** Stages 1–5
- **Scope:** FastAPI app, `POST /chat`, `GET /health`, `POST /chat/reset`, startup checks (DB exists, FTS5 works, Chroma collection populated, Groq key present), `uvicorn` runner.
- **Done when:** `curl localhost:8000/health` returns `{"status":"ok"}`; the three example questions from the brief return sensible answers with non-empty `sources[]`.

---

## M) Git Workflow

- **Claude Code does not run any `git` commands.** All commits are made by the developer.
- After each stage is complete and tested, propose a single conventional-commit message. Suggested messages:

| Stage | Commit message |
|---|---|
| 1 | `feat(config): add settings and pydantic schemas with edge-case validators` |
| 2 | `feat(ingest): idempotent sqlite + fts5 + chromadb pipeline with text dedup` |
| 3 | `feat(retriever): query routing, four retrieval paths, RRF fusion (k=60)` |
| 4 | `feat(rag): groq client, prompt templates, context formatting` |
| 5 | `feat(agent): langgraph state machine with no-results fallback and session memory` |
| 6 | `feat(api): fastapi endpoints, startup checks, uvicorn entrypoint` |

If a stage requires a fix later, propose `fix(<module>): <one-line>` instead.

---

## N) Code Quality Rules

1. **DRY.** Any logic used in two places becomes a helper. Examples already factored out: `parse_timestamp`, `normalise_text`, `compute_text_hash`, `dataset_max_timestamp`, `fetch_posts_by_ids`. Add more as needed; do not inline-duplicate SQL strings or prompt fragments.
2. **Type hints everywhere.** Every function signature, every public attribute. Use `from __future__ import annotations` at the top of every module. Prefer `list[X]`, `dict[str, X]`, `Optional[X]` over `typing.List` etc.
3. **Logging, not `print`.** Use `logging.getLogger(__name__)` per module. Configure the root logger once, in `main.py` and in `__main__` blocks of `ingest.py`. Levels:
   - `DEBUG` — SQL strings, retrieval sizes, RRF scores;
   - `INFO` — pipeline milestones, route decisions, fallback attempts;
   - `WARNING` — bad timestamps, missing fields, ChromaDB upsert skips;
   - `ERROR` — exceptions caught and recovered;
   - `CRITICAL` — startup failures.
4. **Error handling.** Catch narrowly (`sqlite3.Error`, `groq.APIError`, `ValueError`, `chromadb.errors.*`), log with stack trace via `logger.exception(...)`, then either retry, return a typed empty result, or re-raise — never swallow silently.
5. **Idempotency.** `python -m src.ingest` run twice must leave the system in the same state as one run. Use `INSERT OR REPLACE`, `CREATE ... IF NOT EXISTS`, ChromaDB `upsert`. The data-quality log is the one append-only artifact (rotate per ingest by writing a new section header with timestamp, do not truncate).
6. **No hardcoded values.** Every path, port, model name, weight (except the engagement-score weights, which live in DDL by design and are documented), threshold, and toggle goes through `settings`. Magic numbers in code = bug.
7. **Imports.** Standard library first, third-party second, local (`from src...`) third. Absolute imports only.
8. **No global state outside `settings` and `SESSION_STORE`.** DB connections are created on demand or as a thin connection-pool helper (`@contextmanager def get_conn(): ...`).

---

## O) Data Quality Log

Every record dropped, normalised, or flagged at ingest time is recorded.

- **Where:** path from `settings.data_quality_log` (default `./db/data_quality.log`), append mode.
- **Format:** one JSON object per line (JSONL), so the log is grep-able and parseable:
  ```json
  {"ts":"2026-05-10T12:34:56Z","stage":"ingest","issue":"unparsable_timestamp","post_id":"abc-123","detail":"not-a-date"}
  ```
- **Issues to record:**
  - `unparsable_timestamp` — raw string + `post_id`
  - `empty_text` — `post_id` (FTS5 + ChromaDB both skipped)
  - `missing_author` — `post_id`
  - `null_engagement` — `post_id` (counters defaulted to 0)
  - `duplicate_text` — `post_id` + `text_hash` + `canonical_post_id`
  - `unknown_platform_value` — `post_id` + raw platform string (after normalisation; informational only — we never reject)
  - `chroma_skip_no_text` / `chroma_skip_duplicate` — `post_id`
- **Summary log (INFO level, stdout):** at end of `ingest.py`, emit a single summary line:
  ```
  INGEST SUMMARY: total=10000, inserted=10000, fts_indexed=N, chroma_indexed=M,
                  empty_text=A, dup_text=B, bad_timestamp=C, null_engagement=D
  ```
  These counters double as a smoke test — re-running ingestion must produce the same numbers.

---

## Quick reference — example questions resolved end-to-end

| Question | Route | Filter / Source | LLM system prompt |
|---|---|---|---|
| *What topics were trending on Twitter last week?* | `sql_temporal` | `platform='Twitter'` AND `[max_ts - 7d, max_ts]` | "Identify the dominant topics and hashtags in this Twitter window." |
| *Which posts got the highest engagement and what did they have in common?* | `sql_engagement` | `ORDER BY engagement_score DESC LIMIT 20` | "Identify common patterns in hashtags, platforms, topics, and tone." |
| *Summarise the sentiment around #AI posts in the dataset.* | `hashtag_filter` | `'#ai' IN hashtags` | "Summarise sentiment (positive / neutral / negative) and key themes across these posts about #ai. Cite post_ids." |

---

**End of CLAUDE.md.** When in doubt, re-read the relevant section. When this file conflicts with intuition, this file is right.
