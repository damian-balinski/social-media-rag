from __future__ import annotations

import logging
import sqlite3

import chromadb
import uvicorn
from fastapi import FastAPI, HTTPException

from src.agent import reset_session, run_agent
from src.config import settings
from src.schemas import ChatRequest, ChatResponse, ResetRequest, ResetResponse

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Social Media RAG", version="1.0.0")


# ──────────────────────────────────────────────────────────────────────────────
# Startup checks
# ──────────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_checks() -> None:
    # a) SQLite version
    if sqlite3.sqlite_version < "3.35":
        msg = f"SQLite {sqlite3.sqlite_version} < 3.35 — FTS5 generated columns unsupported"
        logger.critical(msg)
        raise RuntimeError(msg)
    logger.info("SQLite version: %s", sqlite3.sqlite_version)

    # b) FTS5 smoke test
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("SELECT fts5(?)", ("test",))
        conn.close()
    except sqlite3.Error as exc:
        msg = f"FTS5 not available in this SQLite build: {exc}"
        logger.critical(msg)
        raise RuntimeError(msg) from exc

    # c) Database file exists and posts table is populated
    if not settings.db_path.exists():
        msg = f"Database not found at {settings.db_path} — run python -m src.ingest first"
        logger.critical(msg)
        raise RuntimeError(msg)
    try:
        db_conn = sqlite3.connect(str(settings.db_path))
        row = db_conn.execute("SELECT COUNT(*) FROM posts").fetchone()
        db_conn.close()
        row_count: int = row[0] if row else 0
        logger.info("posts table row count: %d", row_count)
    except sqlite3.Error as exc:
        msg = f"Failed to query posts table: {exc}"
        logger.critical(msg)
        raise RuntimeError(msg) from exc

    # d) ChromaDB collection populated
    try:
        chroma_client = chromadb.PersistentClient(path=str(settings.chroma_path))
        col = chroma_client.get_collection(settings.chroma_collection)
        chroma_count = col.count()
        if chroma_count == 0:
            msg = f"ChromaDB collection '{settings.chroma_collection}' is empty — run python -m src.ingest first"
            logger.critical(msg)
            raise RuntimeError(msg)
        logger.info("ChromaDB collection '%s' count: %d", settings.chroma_collection, chroma_count)
    except RuntimeError:
        raise
    except Exception as exc:
        msg = f"ChromaDB startup check failed: {exc}"
        logger.critical(msg)
        raise RuntimeError(msg) from exc

    # e) Groq API key present
    if not settings.groq_api_key:
        msg = "GROQ_API_KEY is not set — check your .env file"
        logger.critical(msg)
        raise RuntimeError(msg)
    logger.info("Startup checks passed")


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    logger.info("POST /chat session=%s message_len=%d", req.session_id, len(req.message))
    try:
        answer, sources = run_agent(session_id=req.session_id, question=req.message)
        return ChatResponse(answer=answer, sources=sources)
    except Exception as exc:
        logger.exception("POST /chat failed for session=%s: %s", req.session_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat/reset", response_model=ResetResponse)
async def chat_reset(req: ResetRequest) -> ResetResponse:
    logger.info("POST /chat/reset session=%s", req.session_id)
    reset_session(req.session_id)
    return ResetResponse(session_id=req.session_id)


# ──────────────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )
