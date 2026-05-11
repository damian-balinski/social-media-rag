from __future__ import annotations

import logging

import groq as groq_sdk
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.config import settings
from src.schemas import RetrievedPost

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# LLM client — module-level singleton
# ──────────────────────────────────────────────────────────────────────────────

_llm: ChatGroq = ChatGroq(
    model=settings.groq_model,
    temperature=settings.groq_temperature,
    max_tokens=settings.groq_max_tokens,
    api_key=settings.groq_api_key,
)

# ──────────────────────────────────────────────────────────────────────────────
# System prompt templates (Sections G and J — verbatim)
# ──────────────────────────────────────────────────────────────────────────────

PROMPT_ENGAGEMENT: str = (
    "You are analysing the highest-engagement posts in the dataset. "
    "Identify common patterns in hashtags, platforms, topics, and tone. "
    "Cite post_ids in your answer."
)

PROMPT_HASHTAG: str = (
    "Summarise the key themes across these posts matching the requested "
    "hashtags. Cite post_ids in your answer."
)

PROMPT_HASHTAG_SENTIMENT: str = (
    "Summarise sentiment (positive / neutral / negative) and key themes "
    "across these posts. Cite post_ids in your answer."
)

PROMPT_TEMPORAL: str = (
    "Identify the dominant topics and hashtags in this time window. "
    "Cite post_ids in your answer."
)

PROMPT_HYBRID: str = (
    "Answer the user's question using only the posts provided below. "
    "Cite post_ids in your answer."
)

PROMPT_NO_CONTEXT: str = (
    "No posts found matching this query in the dataset. Reply exactly: "
    "'I couldn\\'t find any posts about that in the dataset.' "
    "Do not hallucinate or invent posts."
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def format_context(posts: list[RetrievedPost]) -> str:
    if not posts:
        return ""
    blocks: list[str] = []
    for p in posts:
        date_str = p.timestamp.strftime("%Y-%m-%d") if p.timestamp else "unknown"
        text_str = p.text if p.text else "(no text)"
        hashtag_str = " ".join(p.hashtags) if p.hashtags else ""
        block = (
            f"[post_id: {p.post_id} | platform: {p.platform} | date: {date_str} | score: {p.score:.2f}]\n"
            f"text: {text_str}\n"
            f"hashtags: {hashtag_str}\n"
            f"engagement: likes={p.likes} shares={p.shares} comments={p.comments} (score={p.engagement_score})\n"
            f"---"
        )
        blocks.append(block)
    return "\n".join(blocks)


def _select_system_prompt(route: str, question: str) -> str:
    if route == "sql_engagement":
        return PROMPT_ENGAGEMENT
    if route == "hashtag_filter":
        if "sentiment" in question.lower():
            return PROMPT_HASHTAG_SENTIMENT
        return PROMPT_HASHTAG
    if route == "sql_temporal":
        return PROMPT_TEMPORAL
    if route == "hybrid":
        return PROMPT_HYBRID
    return PROMPT_NO_CONTEXT


def _extract_sources(answer: str, retrieved: list[RetrievedPost]) -> list[str]:
    retrieved_ids: list[str] = [p.post_id for p in retrieved]
    found: list[str] = [pid for pid in retrieved_ids if pid in answer]
    return found if found else retrieved_ids


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    retrieved: list[RetrievedPost],
    route: str,
    history: list[dict],
) -> tuple[str, list[str]]:
    system_prompt = _select_system_prompt(route, question) if retrieved else PROMPT_NO_CONTEXT

    messages: list = [SystemMessage(content=system_prompt)]

    recent_history = history[-settings.max_history_turns :]
    for turn in recent_history:
        messages.append(HumanMessage(content=turn["question"]))
        messages.append(AIMessage(content=turn["answer"]))

    if retrieved:
        user_content = f"<context>\n{format_context(retrieved)}\n</context>\n\n{question}"
    else:
        user_content = question
    messages.append(HumanMessage(content=user_content))

    try:
        response = _llm.invoke(messages)
        answer: str = response.content
        sources = _extract_sources(answer, retrieved)
        logger.info(
            "generate_answer: route=%s retrieved=%d answer_len=%d sources=%d",
            route, len(retrieved), len(answer), len(sources),
        )
        return answer, sources
    except groq_sdk.APIError as exc:
        logger.exception("Groq API error in generate_answer: %s", exc)
        return "I encountered an error. Please try again.", []
    except Exception as exc:
        logger.exception("Unexpected error in generate_answer: %s", exc)
        return "I encountered an error. Please try again.", []
