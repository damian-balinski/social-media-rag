from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from hashlib import md5
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    timestamp: Optional[datetime] = None
    platform: str
    author_handle: Optional[str] = None
    text: Optional[str] = None
    text_hash: Optional[str] = None
    is_text_duplicate: bool = False
    hashtags: list[str] = Field(default_factory=list)
    hashtags_joined: str = ""
    likes: int = 0
    shares: int = 0
    comments: int = 0
    engagement_present: bool = False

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
    score: float = 0.0
    source: str = "sql"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


class ResetRequest(BaseModel):
    session_id: str


class ResetResponse(BaseModel):
    session_id: str
    reset: bool = True
