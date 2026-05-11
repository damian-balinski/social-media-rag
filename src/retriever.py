from __future__ import annotations

import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Iterator, Optional

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.schemas import RetrievedPost, parse_timestamp

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Routing constants (Section E — verbatim, do not modify)
# ──────────────────────────────────────────────────────────────────────────────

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


def _matches_any(keywords: set[str], text: str) -> bool:
    for kw in keywords:
        pattern = r"\b" + re.escape(kw.replace(" ", r"\s+")) + r"\b"
        if re.search(pattern, text):
            return True
    return False


def route_query(question: str) -> str:
    """Return one of: 'sql_engagement', 'hashtag_filter', 'sql_temporal', 'hybrid'."""
    q = question.lower()
    if _matches_any(ENGAGEMENT_KW, q):
        return "sql_engagement"
    if HASHTAG_PATTERN.search(question) or "hashtag" in q:
        return "hashtag_filter"
    if _matches_any(TEMPORAL_KW, q) or platform_mentioned(question) is not None:
        return "sql_temporal"
    return "hybrid"


# ──────────────────────────────────────────────────────────────────────────────
# DB helper
# ──────────────────────────────────────────────────────────────────────────────

@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(settings.db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# ──────────────────────────────────────────────────────────────────────────────
# ChromaDB + embedding — loaded once at module level
# ──────────────────────────────────────────────────────────────────────────────

_embedding_model: SentenceTransformer = SentenceTransformer(settings.embedding_model)
_chroma_client: chromadb.PersistentClient = chromadb.PersistentClient(
    path=str(settings.chroma_path)
)
_chroma_collection: chromadb.Collection = _chroma_client.get_or_create_collection(
    name=settings.chroma_collection,
    metadata={"hnsw:space": "cosine"},
)


def embed(text: str) -> list[float]:
    return _embedding_model.encode(text, convert_to_numpy=True).tolist()


# ──────────────────────────────────────────────────────────────────────────────
# Shared fetch helper (Section N — DRY)
# ──────────────────────────────────────────────────────────────────────────────

def fetch_posts_by_ids(
    ids: list[str],
    scores: dict[str, float],
    source: str,
) -> list[RetrievedPost]:
    if not ids:
        return []
    placeholders = ",".join("?" * len(ids))
    sql = f"SELECT * FROM posts WHERE post_id IN ({placeholders})"
    logger.debug("fetch_posts_by_ids: fetching %d ids", len(ids))
    with get_conn() as conn:
        rows = conn.execute(sql, ids).fetchall()
    row_by_id: dict[str, sqlite3.Row] = {row["post_id"]: row for row in rows}
    result: list[RetrievedPost] = []
    for pid in ids:
        row = row_by_id.get(pid)
        if row is None:
            continue
        result.append(RetrievedPost(
            post_id=row["post_id"],
            timestamp=parse_timestamp(row["timestamp"]),
            platform=row["platform"],
            author_handle=row["author_handle"],
            text=row["text"],
            hashtags=json.loads(row["hashtags"]),
            likes=row["likes"],
            shares=row["shares"],
            comments=row["comments"],
            engagement_score=row["engagement_score"],
            score=scores.get(pid, 0.0),
            source=source,
        ))
    return result


# ──────────────────────────────────────────────────────────────────────────────
# dataset_max_timestamp (Section G.2)
# ──────────────────────────────────────────────────────────────────────────────

def dataset_max_timestamp(conn: sqlite3.Connection) -> Optional[datetime]:
    row = conn.execute(
        "SELECT MAX(timestamp) FROM posts WHERE timestamp IS NOT NULL"
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return parse_timestamp(row[0])


# ──────────────────────────────────────────────────────────────────────────────
# G.1 sql_engagement_retrieve
# ──────────────────────────────────────────────────────────────────────────────

def sql_engagement_retrieve(top_k: int) -> list[RetrievedPost]:
    sql = (
        "SELECT * FROM posts "
        "ORDER BY COALESCE(engagement_score, 0) DESC, post_id ASC "
        "LIMIT ?"
    )
    logger.debug("sql_engagement: top_k=%d", top_k)
    with get_conn() as conn:
        rows = conn.execute(sql, (top_k,)).fetchall()
    ids = [row["post_id"] for row in rows]
    scores = {pid: 1.0 for pid in ids}
    return fetch_posts_by_ids(ids, scores, "sql")


# ──────────────────────────────────────────────────────────────────────────────
# G.2 sql_temporal_retrieve
# ──────────────────────────────────────────────────────────────────────────────

def _parse_time_window(question: str, max_ts: datetime) -> tuple[datetime, datetime]:
    """Map question phrases to (start, end) timestamps; first match wins."""
    q = question.lower()

    if "today" in q:
        day_start = max_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        return day_start, max_ts

    if "yesterday" in q:
        day_start = max_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        return day_start - timedelta(days=1), day_start

    if any(phrase in q for phrase in ("last week", "this week", "recent", "latest", "trending")):
        return max_ts - timedelta(days=7), max_ts

    if "last month" in q:
        return max_ts - timedelta(days=30), max_ts

    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", question)
    if iso_match:
        try:
            from datetime import date as _date
            d = _date.fromisoformat(iso_match.group(1))
            day_start = datetime(d.year, d.month, d.day, tzinfo=max_ts.tzinfo)
            return day_start, day_start + timedelta(days=1) - timedelta(seconds=1)
        except ValueError:
            pass

    # default: platform present but no time phrase — 7-day window
    return max_ts - timedelta(days=7), max_ts


def sql_temporal_retrieve(question: str, top_k: int) -> list[RetrievedPost]:
    sql = (
        "SELECT * FROM posts "
        "WHERE timestamp IS NOT NULL "
        "  AND timestamp >= ? "
        "  AND timestamp <= ? "
        "  AND (? IS NULL OR platform = ?) "
        "ORDER BY COALESCE(engagement_score, 0) DESC "
        "LIMIT ?"
    )
    with get_conn() as conn:
        max_ts = dataset_max_timestamp(conn)
        if max_ts is None:
            logger.warning("No valid timestamps in dataset; temporal retrieve yields empty")
            return []
        start, end = _parse_time_window(question, max_ts)
        platform = platform_mentioned(question)
        logger.debug(
            "sql_temporal: start=%s end=%s platform=%s top_k=%d",
            start.isoformat(), end.isoformat(), platform, top_k,
        )
        rows = conn.execute(
            sql, (start.isoformat(), end.isoformat(), platform, platform, top_k)
        ).fetchall()

    ids = [row["post_id"] for row in rows]
    scores = {pid: 1.0 for pid in ids}
    return fetch_posts_by_ids(ids, scores, "sql")


# ──────────────────────────────────────────────────────────────────────────────
# G.3 hashtag_filter_retrieve
# ──────────────────────────────────────────────────────────────────────────────

def hashtag_filter_retrieve(question: str, top_k: int) -> list[RetrievedPost]:
    tags: list[str] = [t.lower() for t in re.findall(r"#\w+", question)]

    if tags:
        placeholders = ",".join("?" * len(tags))
        sql = (
            f"SELECT p.* FROM posts p, json_each(p.hashtags) je "
            f"WHERE je.value IN ({placeholders}) "
            f"GROUP BY p.post_id "
            f"ORDER BY COALESCE(p.engagement_score, 0) DESC "
            f"LIMIT ?"
        )
        logger.debug("hashtag_filter (json match): tags=%s top_k=%d", tags, top_k)
        with get_conn() as conn:
            rows = conn.execute(sql, (*tags, top_k)).fetchall()
    else:
        # "hashtag" word without any #xxx — FTS5 over question terms
        fts_query = _fts_query_from(question)
        sql = "SELECT post_id FROM posts_fts WHERE posts_fts MATCH ? LIMIT ?"
        logger.debug("hashtag_filter (fts fallback): fts_query=%r top_k=%d", fts_query, top_k)
        with get_conn() as conn:
            rows = conn.execute(sql, (fts_query, top_k)).fetchall()

    ids = [row["post_id"] for row in rows]
    scores = {pid: 1.0 for pid in ids}
    return fetch_posts_by_ids(ids, scores, "sql")


# ──────────────────────────────────────────────────────────────────────────────
# G.4 hybrid_retrieve — RRF fusion
# ──────────────────────────────────────────────────────────────────────────────

def _fts_query_from(question: str) -> str:
    """Sanitise question into a safe FTS5 MATCH expression."""
    clean = re.sub(r"[^\w\s]", " ", question, flags=re.UNICODE)
    tokens = clean.split()
    return " ".join(tokens) if tokens else '""'


def hybrid_retrieve(question: str, top_k: int) -> list[RetrievedPost]:
    rrf_k: int = settings.rrf_k
    fetch_n: int = top_k * 2
    fts_query = _fts_query_from(question)

    # 1. FTS5
    fts_rows: list[sqlite3.Row] = []
    try:
        with get_conn() as conn:
            fts_rows = conn.execute(
                "SELECT post_id, rank FROM posts_fts WHERE posts_fts MATCH ? ORDER BY rank LIMIT ?",
                (fts_query, fetch_n),
            ).fetchall()
    except sqlite3.Error as exc:
        logger.error("FTS5 query failed: %s", exc)

    # 2. ChromaDB
    chroma_ids: list[str] = []
    try:
        chroma_result = _chroma_collection.query(
            query_embeddings=[embed(question)],
            n_results=fetch_n,
        )
        chroma_ids = chroma_result["ids"][0] if chroma_result["ids"] else []
    except Exception as exc:
        logger.error("ChromaDB query failed: %s", exc)

    logger.debug("hybrid: fts_hits=%d chroma_hits=%d", len(fts_rows), len(chroma_ids))

    # 3. 1-based ranks per source
    fts_rank: dict[str, int] = {row["post_id"]: i + 1 for i, row in enumerate(fts_rows)}
    chroma_rank: dict[str, int] = {pid: i + 1 for i, pid in enumerate(chroma_ids)}

    # 4. RRF score over union of post_ids
    all_ids: set[str] = set(fts_rank) | set(chroma_rank)
    scored: dict[str, float] = {}
    for pid in all_ids:
        s = 0.0
        if pid in fts_rank:
            s += 1.0 / (rrf_k + fts_rank[pid])
        if pid in chroma_rank:
            s += 1.0 / (rrf_k + chroma_rank[pid])
        scored[pid] = s
    logger.debug("hybrid: RRF scored %d candidates", len(scored))

    # 5. Expand ChromaDB hits via text_hash JOIN (Section H)
    if chroma_ids:
        try:
            ch_ph = ",".join("?" * len(chroma_ids))
            with get_conn() as conn:
                hash_rows = conn.execute(
                    f"SELECT post_id, text_hash FROM posts "
                    f"WHERE post_id IN ({ch_ph}) AND text_hash IS NOT NULL",
                    chroma_ids,
                ).fetchall()
                hash_to_canonical: dict[str, str] = {
                    row["text_hash"]: row["post_id"] for row in hash_rows
                }
                if hash_to_canonical:
                    hashes = list(hash_to_canonical.keys())
                    h_ph = ",".join("?" * len(hashes))
                    expanded = conn.execute(
                        f"SELECT post_id, text_hash FROM posts WHERE text_hash IN ({h_ph})",
                        hashes,
                    ).fetchall()
                    for row in expanded:
                        expanded_pid = row["post_id"]
                        if expanded_pid not in scored:
                            canonical_id = hash_to_canonical.get(row["text_hash"])
                            if canonical_id and canonical_id in scored:
                                scored[expanded_pid] = scored[canonical_id]
                                logger.debug(
                                    "hybrid: expanded duplicate %s inherits score from %s",
                                    expanded_pid, canonical_id,
                                )
        except sqlite3.Error as exc:
            logger.error("text_hash expansion failed: %s", exc)

    # 6. Sort by RRF score DESC, take top_k
    top_ids = sorted(scored, key=lambda pid: scored[pid], reverse=True)[:top_k]
    logger.debug("hybrid: returning %d posts from %d candidates", len(top_ids), len(scored))

    return fetch_posts_by_ids(top_ids, scored, "hybrid")


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def retrieve(question: str, top_k: int = settings.top_k) -> tuple[list[RetrievedPost], str]:
    route = route_query(question)
    logger.info("Route: %r -> %s", question[:80], route)

    posts: list[RetrievedPost]
    if route == "sql_engagement":
        posts = sql_engagement_retrieve(top_k)
    elif route == "sql_temporal":
        posts = sql_temporal_retrieve(question, top_k)
    elif route == "hashtag_filter":
        posts = hashtag_filter_retrieve(question, top_k)
    else:
        posts = hybrid_retrieve(question, top_k)

    logger.debug("retrieve: route=%s returned %d posts", route, len(posts))
    return posts, route
