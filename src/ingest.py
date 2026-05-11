from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Generator

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import settings
from src.schemas import (
    NormalisedPost,
    RawPost,
    compute_text_hash,
    normalise_text,
    parse_timestamp,
)

logger = logging.getLogger(__name__)

_KNOWN_PLATFORMS: frozenset[str] = frozenset({
    "Twitter", "Instagram", "Reddit", "Facebook", "Linkedin", "Tiktok",
})

_CHROMA_BATCH_SIZE: int = 100

# ── DDL ───────────────────────────────────────────────────────────────────────

_DDL_POSTS = """
CREATE TABLE IF NOT EXISTS posts (
    post_id            TEXT PRIMARY KEY,
    timestamp          TEXT,
    platform           TEXT NOT NULL,
    author_handle      TEXT,
    text               TEXT,
    text_hash          TEXT,
    is_text_duplicate  INTEGER NOT NULL DEFAULT 0,
    hashtags           TEXT NOT NULL DEFAULT '[]',
    hashtags_joined    TEXT NOT NULL DEFAULT '',
    likes              INTEGER NOT NULL DEFAULT 0,
    shares             INTEGER NOT NULL DEFAULT 0,
    comments           INTEGER NOT NULL DEFAULT 0,
    engagement_present INTEGER NOT NULL DEFAULT 0,
    engagement_score   INTEGER GENERATED ALWAYS AS
                       (likes + (shares * 3) + (comments * 2)) STORED
)
"""

_DDL_INDEXES: list[str] = [
    "CREATE INDEX IF NOT EXISTS idx_posts_timestamp        ON posts(timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_posts_platform         ON posts(platform)",
    "CREATE INDEX IF NOT EXISTS idx_posts_engagement_score ON posts(engagement_score DESC)",
    "CREATE INDEX IF NOT EXISTS idx_posts_text_hash        ON posts(text_hash)",
    "CREATE INDEX IF NOT EXISTS idx_posts_platform_ts      ON posts(platform, timestamp)",
]

_DDL_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS posts_fts USING fts5(
    post_id UNINDEXED,
    text,
    hashtags_joined,
    tokenize = 'unicode61'
)
"""

_SQL_INSERT = """
INSERT OR REPLACE INTO posts (
    post_id, timestamp, platform, author_handle, text, text_hash,
    is_text_duplicate, hashtags, hashtags_joined, likes, shares, comments,
    engagement_present
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

# ── Connection helper ─────────────────────────────────────────────────────────

@contextmanager
def get_conn() -> Generator[sqlite3.Connection, None, None]:
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()

# ── Startup checks ────────────────────────────────────────────────────────────

def _verify_sqlite() -> None:
    if sqlite3.sqlite_version < "3.35":
        msg = f"SQLite {sqlite3.sqlite_version} is too old; need >= 3.35"
        logger.critical(msg)
        raise RuntimeError(msg)
    try:
        smoke = sqlite3.connect(":memory:")
        smoke.execute("CREATE VIRTUAL TABLE _smoke USING fts5(x)")
        smoke.close()
    except sqlite3.Error as exc:
        logger.critical("FTS5 smoke test failed: %s", exc)
        raise RuntimeError("FTS5 unavailable in this SQLite build") from exc
    logger.info("SQLite %s OK, FTS5 available", sqlite3.sqlite_version)

# ── Schema setup ──────────────────────────────────────────────────────────────

def _setup_schema(conn: sqlite3.Connection) -> None:
    conn.execute(_DDL_POSTS)
    for ddl in _DDL_INDEXES:
        conn.execute(ddl)
    conn.execute(_DDL_FTS5)

# ── ChromaDB ──────────────────────────────────────────────────────────────────

def _get_chroma_collection() -> chromadb.Collection:
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    ef = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

# ── Data quality log ──────────────────────────────────────────────────────────

def _write_quality(fh: IO[str], issue: str, post_id: str, detail: str = "") -> None:
    record = {
        "ts": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": "ingest",
        "issue": issue,
        "post_id": post_id,
        "detail": detail,
    }
    fh.write(json.dumps(record) + "\n")

# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_ingest() -> None:
    _verify_sqlite()

    dq_path: Path = settings.data_quality_log
    dq_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading posts from %s", settings.data_path)
    raw_list: list[dict] = json.loads(settings.data_path.read_text(encoding="utf-8"))
    logger.info("Loaded %d raw records", len(raw_list))

    with get_conn() as conn:
        _setup_schema(conn)
    logger.info("SQLite schema ready at %s", settings.db_path)

    collection = _get_chroma_collection()
    logger.info("ChromaDB collection '%s' ready at %s", settings.chroma_collection, settings.chroma_path)

    counters: dict[str, int] = {
        "total": 0,
        "inserted": 0,
        "fts_indexed": 0,
        "chroma_indexed": 0,
        "empty_text": 0,
        "dup_text": 0,
        "bad_timestamp": 0,
        "null_engagement": 0,
    }

    seen_hashes: dict[str, str] = {}   # text_hash → canonical post_id
    # keyed by post_id so a second occurrence of the same id overwrites the first
    chroma_batch: dict[str, tuple[str, dict]] = {}  # post_id → (document, metadata)

    def _flush_chroma() -> None:
        if not chroma_batch:
            return
        ids = list(chroma_batch.keys())
        docs = [chroma_batch[pid][0] for pid in ids]
        metas = [chroma_batch[pid][1] for pid in ids]
        try:
            collection.upsert(ids=ids, documents=docs, metadatas=metas)
            counters["chroma_indexed"] += len(ids)
            logger.debug("ChromaDB upserted %d docs (running total: %d)", len(ids), counters["chroma_indexed"])
        except Exception as exc:
            logger.exception("ChromaDB upsert failed for batch of %d: %s", len(ids), exc)
            raise
        finally:
            chroma_batch.clear()

    with dq_path.open("a", encoding="utf-8") as dq_fh:
        run_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_quality(dq_fh, "run_start", "", run_ts)

        with get_conn() as conn:

            for raw_dict in raw_list:
                counters["total"] += 1

                try:
                    raw = RawPost(**raw_dict)
                except (ValueError, TypeError) as exc:
                    logger.exception("Failed to parse record %s: %s", raw_dict.get("post_id"), exc)
                    continue

                # ── quality flags ────────────────────────────────────────────

                if not raw.author_handle or not str(raw.author_handle).strip():
                    _write_quality(dq_fh, "missing_author", raw.post_id, "")

                if raw.engagement is None:
                    counters["null_engagement"] += 1
                    _write_quality(dq_fh, "null_engagement", raw.post_id, "")

                # ── field normalisation ───────────────────────────────────────

                ts = parse_timestamp(raw.timestamp)
                if raw.timestamp and ts is None:
                    counters["bad_timestamp"] += 1
                    _write_quality(dq_fh, "unparsable_timestamp", raw.post_id, str(raw.timestamp))

                text = normalise_text(raw.text)
                if text is None:
                    counters["empty_text"] += 1
                    _write_quality(dq_fh, "empty_text", raw.post_id, "")

                likes = raw.engagement.likes if raw.engagement else 0
                shares = raw.engagement.shares if raw.engagement else 0
                comments = raw.engagement.comments if raw.engagement else 0
                author = (raw.author_handle or "").strip() or None

                try:
                    norm = NormalisedPost(
                        post_id=raw.post_id,
                        timestamp=ts,
                        platform=raw.platform,
                        author_handle=author,
                        text=text,
                        text_hash=None,
                        is_text_duplicate=False,
                        hashtags=raw.hashtags,
                        hashtags_joined="",
                        likes=likes,
                        shares=shares,
                        comments=comments,
                        engagement_present=raw.engagement is not None,
                    )
                except ValueError as exc:
                    logger.exception("Normalisation failed for post %s: %s", raw.post_id, exc)
                    continue

                if norm.platform not in _KNOWN_PLATFORMS:
                    _write_quality(dq_fh, "unknown_platform_value", norm.post_id, norm.platform)

                # ── duplicate detection ───────────────────────────────────────

                text_hash = compute_text_hash(norm.text)
                canonical_id: str | None = seen_hashes.get(text_hash) if text_hash else None
                is_duplicate = (
                    text_hash is not None
                    and canonical_id is not None
                    and canonical_id != norm.post_id
                )

                if is_duplicate:
                    counters["dup_text"] += 1
                    _write_quality(
                        dq_fh, "duplicate_text", norm.post_id,
                        json.dumps({"text_hash": text_hash, "canonical_post_id": canonical_id}),
                    )
                elif text_hash is not None:
                    seen_hashes[text_hash] = norm.post_id

                norm = norm.model_copy(update={
                    "hashtags_joined": " ".join(norm.hashtags),
                    "text_hash": text_hash,
                    "is_text_duplicate": is_duplicate,
                })

                # ── SQLite insert ─────────────────────────────────────────────

                conn.execute(
                    _SQL_INSERT,
                    (
                        norm.post_id,
                        norm.timestamp.isoformat() if norm.timestamp else None,
                        norm.platform,
                        norm.author_handle,
                        norm.text,
                        norm.text_hash,
                        int(norm.is_text_duplicate),
                        json.dumps(norm.hashtags),
                        norm.hashtags_joined,
                        norm.likes,
                        norm.shares,
                        norm.comments,
                        int(norm.engagement_present),
                    ),
                )
                counters["inserted"] += 1

                # ── ChromaDB queue ────────────────────────────────────────────

                if norm.text is None:
                    _write_quality(dq_fh, "chroma_skip_no_text", norm.post_id, "")
                elif is_duplicate:
                    _write_quality(dq_fh, "chroma_skip_duplicate", norm.post_id, text_hash or "")
                else:
                    chroma_batch[norm.post_id] = (norm.text, {"text_hash": text_hash or ""})
                    if len(chroma_batch) >= _CHROMA_BATCH_SIZE:
                        _flush_chroma()

            # final ChromaDB flush
            _flush_chroma()

            # ── FTS5 rebuild ──────────────────────────────────────────────────
            logger.info("Rebuilding FTS5 index...")
            conn.execute("DELETE FROM posts_fts")
            conn.execute(
                "INSERT INTO posts_fts (post_id, text, hashtags_joined) "
                "SELECT post_id, text, hashtags_joined FROM posts WHERE text IS NOT NULL"
            )
            counters["fts_indexed"] = conn.execute("SELECT COUNT(*) FROM posts_fts").fetchone()[0]
            logger.info("FTS5 index rebuilt: %d rows", counters["fts_indexed"])

    logger.info(
        "INGEST SUMMARY: total=%d, inserted=%d, fts_indexed=%d, chroma_indexed=%d, "
        "empty_text=%d, dup_text=%d, bad_timestamp=%d, null_engagement=%d",
        counters["total"],
        counters["inserted"],
        counters["fts_indexed"],
        counters["chroma_indexed"],
        counters["empty_text"],
        counters["dup_text"],
        counters["bad_timestamp"],
        counters["null_engagement"],
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    run_ingest()
