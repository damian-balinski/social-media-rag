from __future__ import annotations

import logging
import re
import sqlite3

from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph

from src.config import settings
from src.rag import generate_answer
from src.retriever import fetch_posts_by_ids, get_conn, hybrid_retrieve, retrieve, route_query
from src.schemas import RetrievedPost

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Session store — only global state besides settings
# ──────────────────────────────────────────────────────────────────────────────

SESSION_STORE: dict[str, list[dict]] = {}


# ──────────────────────────────────────────────────────────────────────────────
# LangGraph state
# ──────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question:         str
    session_id:       str
    route:            str
    retrieved:        list[RetrievedPost]
    answer:           str
    sources:          list[str]
    fallback_attempt: int
    history:          list[dict]


# ──────────────────────────────────────────────────────────────────────────────
# Node functions
# ──────────────────────────────────────────────────────────────────────────────

def route_node(state: AgentState) -> dict:
    session_history = SESSION_STORE.get(state["session_id"], [])
    history = session_history[-settings.max_history_turns :]
    route = route_query(state["question"])
    logger.info(
        "route_node: session=%s route=%s history_turns=%d",
        state["session_id"], route, len(history),
    )
    return {"route": route, "history": history, "fallback_attempt": 0}


def retrieve_node(state: AgentState) -> dict:
    posts, route = retrieve(state["question"], top_k=settings.top_k)
    logger.debug("retrieve_node: route=%s retrieved=%d", route, len(posts))
    return {"retrieved": posts, "route": route}


def check_results_node(state: AgentState) -> str:
    """Conditional router — returns edge label, not state updates."""
    if len(state["retrieved"]) > 0:
        return "generate"
    if not settings.fallback_expand_search:
        return "generate_no_context"
    attempt = state["fallback_attempt"]
    if attempt == 0:
        return "fallback_broad"
    if attempt == 1:
        return "fallback_fts"
    return "generate_no_context"


def _sanitize_fts_query(question: str) -> str:
    clean = re.sub(r"[^\w\s]", " ", question, flags=re.UNICODE)
    tokens = clean.split()
    return " ".join(tokens) if tokens else '""'


def no_results_handler_node(state: AgentState) -> dict:
    attempt = state["fallback_attempt"]
    question = state["question"]
    top_k = settings.top_k
    posts: list[RetrievedPost] = []

    if attempt == 0:
        logger.info("no_results_handler: attempt=1 strategy=broad")
        posts = hybrid_retrieve(question, top_k=top_k * 2)
    else:
        logger.info("no_results_handler: attempt=2 strategy=fts_only")
        fts_query = _sanitize_fts_query(question)
        try:
            with get_conn() as conn:
                rows = conn.execute(
                    "SELECT post_id FROM posts_fts WHERE posts_fts MATCH ? LIMIT ?",
                    (fts_query, top_k),
                ).fetchall()
            ids: list[str] = [row["post_id"] for row in rows]
            scores: dict[str, float] = {pid: 1.0 for pid in ids}
            posts = fetch_posts_by_ids(ids, scores, "fts5")
        except sqlite3.Error as exc:
            logger.exception("fts_only fallback query failed: %s", exc)

    logger.debug(
        "no_results_handler: new_attempt=%d posts_found=%d",
        attempt + 1, len(posts),
    )
    return {"retrieved": posts, "fallback_attempt": attempt + 1}


def _save_turn(session_id: str, question: str, answer: str) -> None:
    turns = SESSION_STORE.setdefault(session_id, [])
    turns.append({"question": question, "answer": answer})
    if len(turns) > settings.max_history_turns:
        SESSION_STORE[session_id] = turns[-settings.max_history_turns :]


def generate_node(state: AgentState) -> dict:
    question = state["question"]
    answer, sources = generate_answer(
        question=question,
        retrieved=state["retrieved"],
        route=state["route"],
        history=state["history"],
    )
    _save_turn(state["session_id"], question, answer)
    return {"answer": answer, "sources": sources}


def generate_no_context_node(state: AgentState) -> dict:
    question = state["question"]
    answer, _ = generate_answer(
        question=question,
        retrieved=[],
        route=state["route"],
        history=state["history"],
    )
    _save_turn(state["session_id"], question, answer)
    return {"answer": answer, "sources": []}


# ──────────────────────────────────────────────────────────────────────────────
# Build the LangGraph graph
# ──────────────────────────────────────────────────────────────────────────────

_CONDITIONAL_MAP: dict[str, str] = {
    "generate": "generate_node",
    "fallback_broad": "no_results_handler_node",
    "fallback_fts": "no_results_handler_node",
    "generate_no_context": "generate_no_context_node",
}

_graph: StateGraph = StateGraph(AgentState)

_graph.add_node("route_node", route_node)
_graph.add_node("retrieve_node", retrieve_node)
_graph.add_node("no_results_handler_node", no_results_handler_node)
_graph.add_node("generate_node", generate_node)
_graph.add_node("generate_no_context_node", generate_no_context_node)

_graph.add_edge(START, "route_node")
_graph.add_edge("route_node", "retrieve_node")
_graph.add_conditional_edges("retrieve_node", check_results_node, _CONDITIONAL_MAP)
_graph.add_conditional_edges("no_results_handler_node", check_results_node, _CONDITIONAL_MAP)
_graph.add_edge("generate_node", END)
_graph.add_edge("generate_no_context_node", END)

_compiled_graph = _graph.compile()


# ──────────────────────────────────────────────────────────────────────────────
# Public entry points
# ──────────────────────────────────────────────────────────────────────────────

def run_agent(session_id: str, question: str) -> tuple[str, list[str]]:
    logger.info("run_agent: session=%s question=%r", session_id, question[:80])
    initial_state: AgentState = {
        "question": question,
        "session_id": session_id,
        "route": "",
        "retrieved": [],
        "answer": "",
        "sources": [],
        "fallback_attempt": 0,
        "history": [],
    }
    final_state = _compiled_graph.invoke(initial_state)
    return final_state["answer"], final_state["sources"]


def reset_session(session_id: str) -> None:
    SESSION_STORE.pop(session_id, None)
