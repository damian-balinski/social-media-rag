# social-media-rag

A retrieval-augmented generation system for answering natural-language questions over a corpus of 10,000 social media posts. Because the full dataset exceeds any practical LLM context window, the system selectively retrieves the 20 most relevant posts before each generation call. It is exposed as a stateful, multi-turn chat API with per-session conversation memory.

---

## Architecture Overview

```
posts.json
    │
    ▼
src/ingest.py          normalize → deduplicate → hash → validate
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
src/rag.py             formats context + route-specific system prompt → Groq LLM
    │
    ▼
answer + sources[]     post_ids cited in the answer
```

Session memory is held in-process (`SESSION_STORE`). Each `/chat` call prepends the last 6 turns of the session to the prompt, enabling coherent multi-turn dialogue ("What hashtags did *those* posts use?").

---

## Tech Stack

| Component | Choice | Rationale |
|---|---|---|
| **LLM** | Groq `llama-3.3-70b-versatile` | Low-latency inference via Groq's LPU hardware; OpenAI-compatible API; strong instruction-following at 70B scale |
| **Agent framework** | LangGraph | Explicit, inspectable state machine with typed nodes and conditional edges; avoids the hidden magic of chain-based frameworks |
| **Vector store** | ChromaDB | Embedded (no separate server), persistent, straightforward Python API; sufficient for 10k-scale collections |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Fast CPU-friendly model; 384-dim embeddings; strong semantic retrieval for short social-media texts |
| **Structured store** | SQLite + FTS5 | Zero-dependency, file-based; FTS5 provides efficient built-in full-text search with BM25 ranking; generated columns make engagement score indexable without application logic |
| **API layer** | FastAPI + uvicorn | Async, typed, auto-generates OpenAPI docs; minimal boilerplate |
| **Validation** | Pydantic v2 | Strict schemas with field validators; catches every data-quality edge case at ingest time rather than at query time |
| **Config** | pydantic-settings | Single `.env`-driven `Settings` singleton; no hardcoded values anywhere in application code |

---

## Quick Start

### Prerequisites

- Python **3.11.9** (the project targets 3.11 specifically; 3.12+ is not tested)
- A [Groq API key](https://console.groq.com)

### Installation

IMPORTANT: Always create the virtual environment using Python 3.11.

```bash
git clone https://github.com/damian-balinski/social-media-rag
cd social-media-rag

# Linux/Mac:
python3.11 -m venv .venv
# Windows:
py -3.11 -m venv .venv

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
# All other defaults can be used without modification for local development. 
```

### Ingest

Populates SQLite (all 10 000 posts) and ChromaDB (unique texts only). Safe to re-run - fully idempotent.

```bash
python -m src.ingest
```
Expected output on completion:
```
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
  -d '{"session_id":"demo","message":"What topics were trending on Twitter last week?"}' \
  | python -m json.tool

# Windows (PowerShell):
Invoke-WebRequest -Uri http://localhost:8000/chat -Method POST -ContentType "application/json" -Body '{"session_id":"demo","message":"What topics were trending on Twitter last week?"}' -UseBasicParsing | Select-Object -ExpandProperty Content
```

**Interactive API docs:**

Open `http://localhost:8000/docs` for the auto-generated Swagger UI with all three endpoints (`POST /chat`, `GET /health`, `POST /chat/reset`).

---

## Retrieval Strategy

### Four paths instead of pure vector search

Social media analytics questions fall into distinct categories that vector similarity handles poorly on its own:

| Question type | Example | Best signal |
|---|---|---|
| **Engagement** | "Which posts went viral?" | Exact numeric sort on `engagement_score` |
| **Temporal** | "What was trending last week?" | Date-range filter on `timestamp` |
| **Hashtag** | "Sentiment around #AI" | Exact tag membership in JSON array |
| **Semantic** | "Discussions about burnout" | Dense vector similarity |

A router (`route_query`) classifies each question using keyword matching and dispatches to the appropriate path. This avoids the common failure mode where a pure-vector system returns semantically similar but temporally or structurally irrelevant posts.

### Why RRF for hybrid retrieval?

The hybrid path (triggered when no specialised path matches) fuses FTS5 (lexical/BM25) and ChromaDB (semantic) results using **Reciprocal Rank Fusion** with `k=60`. RRF is score-scale-agnostic: it combines rank positions rather than raw scores, which avoids the need to normalize across incompatible scoring systems (BM25 vs cosine distance). The constant `k=60` is the standard value from the original RRF paper and smooths rank differences between the two sources.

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

- **Persistent session store** - swap `SESSION_STORE` for Redis with TTL-based expiry; add a session listing endpoint for observability.
- **Streaming responses** - use FastAPI `StreamingResponse` + LangChain streaming callbacks so the client sees tokens as they arrive rather than waiting for the full answer.
- **Re-ranking** - add a cross-encoder re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) after the initial retrieval pass to improve precision before the LLM call.
- **Structured citations** - prompt the LLM to return citations in a structured format (JSON array) rather than extracting `post_id` substrings from free text; more reliable `sources[]`.
- **Evaluation harness** - a small golden dataset of question/expected-source pairs to measure retrieval recall and answer quality across code changes.
- **Rate limiting & auth** - API key middleware and per-key rate limiting before any public exposure.
- **Async DB access** - replace synchronous `sqlite3` calls with `aiosqlite` so DB I/O does not block the uvicorn event loop under concurrent requests.
- **Docker Compose setup** - containerise the app with a one-command `docker compose up` that handles ingest, model download, and server startup in the correct order.

---

## AI Tools

I used AI tooling throughout this project, deliberately and transparently.

**Architecture & specification - Claude Opus.**
Before writing any code I spent significant time producing `CLAUDE.md` - a detailed
specification that captured every design decision upfront: the full SQLite schema,
all four retrieval paths with exact SQL, the RRF formula, the duplicate text strategy,
every data quality edge case, and the LangGraph state transitions. This document acted
as a contract for the entire implementation. Claude Opus was used to work through the
problem space and stress-test the architecture during this phase.

**Implementation - Claude Code.**
Implementation was developed iteratively inside VS Code with Claude Code assistance,
using `CLAUDE.md` as the architectural reference throughout the project.

**Debugging & decisions - Claude.ai.**
Used throughout as a thinking partner to pressure-test tradeoffs, verify architectural
decisions, and diagnose unexpected behaviour.

**Library documentation - Perplexity.**
Used for quick lookups of current API documentation (ChromaDB, LangGraph, pydantic-settings)
to avoid relying on potentially stale training data.

**What I owned.**
I caught and fixed real bugs - for example, the query router originally used plain
substring matching, which caused "topics" to match the keyword "top" and incorrectly
route temporal queries to the engagement retrieval path.

Key architectural decisions included using RRF instead of score normalization,
keeping duplicate posts in SQLite while deduplicating embeddings in ChromaDB,
and supporting dataset-relative timestamps for temporal queries.

AI tools accelerated iteration and implementation speed.

---

## Example Conversation
> multi-turn context (turn 2 resolves "those topics" from turn 1)
---

**User:** What topics were trending on Twitter last week?

**Assistant:** Based on the provided Twitter posts, the dominant topics and hashtags from last week include:

1. **Climate Change and Sustainability**: Posts with hashtags like #greenenergy, #globalwarming, #netzero, and #sustainability were popular.
2. **Health and Wellness**: Posts with hashtags like #health, #nutrition, #wellness, and #mentalhealth were trending.
3. **Technology and AI**: Posts with hashtags like #ai, #machinelearning, #llm, and #bitcoin were popular.
4. **Finance and Economy**: Posts with hashtags like #stocks, #economy, #crypto, and #investing were trending.
5. **Innovation and Code Review**: Posts with hashtags like #innovation and #python were also present.

These topics were the most dominant on Twitter last week, with a significant number of posts and engagements.

*Sources: ef53b0b8, ad45056b, a8f96546 (and 10 more)*

---

**User:** Which of those topics had the most posts and what were people saying?

**Assistant:** Based on the provided dataset, the topics with the most posts are:

1. **Technology and Innovation**: This topic has 7 posts. People are discussing the latest advancements in AI, machine learning, and innovation, with a focus on their impact on various industries.
2. **Entertainment and Media**: This topic has 5 posts. People are discussing the latest trends in gaming, streaming, and movies, with a focus on their impact on popular culture.
3. **Climate Change and Sustainability**: This topic has 4 posts. People are discussing the importance of addressing climate change, the progress made in renewable energy, and the need for sustainable practices.

The most discussed topic is **Technology and Innovation**, with people sharing their thoughts on the latest advancements in AI, machine learning, and innovation. The tone of the posts is generally positive, with people expressing excitement and curiosity about the potential applications of these technologies.

Some common patterns in hashtags include:
#gaming and #streaming, which are often used together to discuss the latest trends in entertainment
#climatechange and #sustainability, which are often used together to discuss environmental issues
#innovation and #tech, which are often used together to discuss the latest advancements in technology

The tone of the posts is generally informative, with people sharing their thoughts and opinions on various topics. However, some posts also have a more conversational tone, with people engaging in discussions and debates with each other.

*Sources: 46507009, a7ade52d, 669ec9ad, 16ac258c, e8036ea3 (and 9 more)*

---

**User:** Which posts got the highest engagement and what did they have in common?

**Assistant:** The top 5 posts with the highest engagement are:

1. **post_id: 46507009** (score: 8467) - "Gaming has become the dominant entertainment medium and the industry still underestimates it." (Instagram)
2. **post_id: a7ade52d** (score: 8446) - "Solar capacity added globally this year already exceeds all previous years combined. Progress is real." (Reddit)
3. **post_id: 669ec9ad** (score: 8255) - "The cost of inaction on climate change is orders of magnitude higher than the cost of acting now." (Twitter)
4. **post_id: b76838d8** (score: 8022) - "Watching live sport is still an irreplaceable experience. Nothing like it." (LinkedIn)
5. **post_id: 16ac258c** (score: 7512) - "The soundtrack on this film is doing serious heavy lifting." (Instagram)

These posts have several commonalities:

* **Platforms:** The top 2 posts are from Instagram and Reddit, while the next 3 posts are from Twitter, LinkedIn, and Instagram, respectively. This suggests that high-engagement posts can come from various platforms.
* **Topics:** The topics of these posts are diverse, including gaming, climate change, sports, and entertainment. However, they all seem to be related to popular culture, technology, or social issues.
* **Tone:** The tone of these posts is generally informative, thought-provoking, or enthusiastic. They often express a strong opinion or highlight an interesting fact, which can spark engagement and discussion.
* **Hashtags:** The use of relevant hashtags is common among these posts. For example, post_id 46507009 uses #gaming, #movies, and #popculture, while post_id a7ade52d uses #climatechange, #globalwarming, and #sustainability.
* **Engagement metrics:** The engagement metrics for these posts are high, with a large number of likes, shares, and comments. This suggests that the posts are resonating with the audience and encouraging interaction.

Overall, the commonalities among these high-engagement posts suggest that a combination of factors, including platform, topic, tone, and hashtag usage, can contribute to a post's success in terms of engagement.

*Sources: 46507009, a7ade52d, 669ec9ad, b76838d8, 16ac258c*

---

**User:** Summarise the sentiment around #AI posts in the dataset.

**Assistant:** The sentiment around #AI posts in the dataset is overwhelmingly **positive**. The majority of the posts express excitement, fascination, and optimism about the potential of AI and its applications. Many posts highlight the advancements and achievements in the field, such as the capabilities of large language models (LLMs) and the potential of AI to revolutionize various industries.

Some common themes and sentiments expressed in the posts include:

1. **Excitement and fascination**: Many posts express a sense of wonder and awe at the capabilities of AI and its potential to transform various aspects of life.
2. **Optimism**: Posts often convey a sense of optimism about the future of AI and its potential to solve complex problems and improve people's lives.
3. **Enthusiasm for innovation**: Many posts highlight the innovative applications of AI and the potential for new technologies to emerge.
4. **Recognition of challenges**: Some posts acknowledge the challenges and limitations of AI, such as the context window problem, but these are often framed as opportunities for further research and development.

The tone of the posts is generally informative, enthusiastic, and encouraging, with many authors sharing their personal experiences and insights about AI. The use of hashtags such as #AI, #machinelearning, #generativeai, and #chatgpt suggests a sense of community and shared interest in the topic. Overall, the sentiment around #AI posts in the dataset is positive and excited, reflecting a sense of anticipation and enthusiasm for the potential of AI to shape the future.

*Sources: 87ed26d7, 259259bd, 16201af7 (and 17 more)*