"""
LangGraph RAG Workflow

  Question → Rewrite (follow-ups) → Retrieve → Validate → Generate → Respond
"""

import logging
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END

from utils.llm import generate
from utils.embeddings import retrieve_relevant_chunks
from utils.retriever import (
    QA_SYSTEM_PROMPT,
    build_qa_prompt,
    build_search_query_prompt,
    format_context_for_prompt,
    format_sources_for_display,
)

logger = logging.getLogger(__name__)

TOP_K = 6
MIN_RELEVANCE = 0.35

NO_CONTEXT_ANSWER = (
    "I couldn't find relevant information in the uploaded documents to answer that. "
    "Try rephrasing your question, or upload a document that covers this topic."
)


class RAGState(TypedDict, total=False):
    question: str
    history: List[Dict[str, str]]
    collection: Any
    source_filter: Optional[str]
    search_query: str
    retrieved_chunks: List[Dict[str, Any]]
    context: str
    has_context: bool
    answer: str
    sources: List[Dict[str, Any]]
    error: Optional[str]


# ── Nodes ─────────────────────────────────────────────────────────────────────

def rewrite_node(state: RAGState) -> dict:
    """Turn a follow-up question into a standalone search query using chat history."""
    history = state.get("history") or []
    if not history:
        return {"search_query": state["question"]}
    try:
        query = generate(build_search_query_prompt(state["question"], history), temperature=0.0, max_tokens=2048).strip()
        logger.info(f"[Rewrite] {state['question'][:60]!r} -> {query[:80]!r}")
        return {"search_query": query or state["question"]}
    except Exception as e:  # fall back to the raw question
        logger.warning(f"[Rewrite] failed, using raw question: {e}")
        return {"search_query": state["question"]}


def retrieval_node(state: RAGState) -> dict:
    try:
        chunks = retrieve_relevant_chunks(
            state["search_query"], state["collection"], n_results=TOP_K, source_filter=state.get("source_filter")
        )
        logger.info(f"[Retrieval] {len(chunks)} chunks")
        return {"retrieved_chunks": chunks}
    except Exception as e:
        logger.exception("[Retrieval] failed")
        return {"retrieved_chunks": [], "error": f"Retrieval failed: {e}"}


def validation_node(state: RAGState) -> dict:
    relevant = [c for c in state.get("retrieved_chunks", []) if c.get("relevance_score", 0) >= MIN_RELEVANCE]
    if not relevant:
        return {"has_context": False, "context": "", "sources": [], "retrieved_chunks": []}
    return {
        "has_context": True,
        "context": format_context_for_prompt(relevant),
        "sources": format_sources_for_display(relevant),
        "retrieved_chunks": relevant,
    }


def generation_node(state: RAGState) -> dict:
    try:
        prompt = build_qa_prompt(state["question"], state["context"], state.get("history"))
        return {"answer": generate(prompt, temperature=0.2, system=QA_SYSTEM_PROMPT)}
    except Exception as e:
        logger.exception("[Generation] failed")
        return {"answer": "", "error": f"Answer generation failed: {e}"}


def no_context_node(state: RAGState) -> dict:
    return {"answer": NO_CONTEXT_ANSWER, "sources": []}


def route_after_validation(state: RAGState) -> str:
    if state.get("error"):
        return "end"
    return "generation" if state.get("has_context") else "no_context"


# ── Graph (compiled once) ─────────────────────────────────────────────────────

def build_rag_graph():
    g = StateGraph(RAGState)
    g.add_node("rewrite", rewrite_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("validation", validation_node)
    g.add_node("generation", generation_node)
    g.add_node("no_context", no_context_node)

    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieval")
    g.add_edge("retrieval", "validation")
    g.add_conditional_edges(
        "validation",
        route_after_validation,
        {"generation": "generation", "no_context": "no_context", "end": END},
    )
    g.add_edge("generation", END)
    g.add_edge("no_context", END)
    return g.compile()


RAG_GRAPH = build_rag_graph()


def run_rag_pipeline(
    question: str, collection, history: List[Dict[str, str]] | None = None, source_filter: Optional[str] = None
) -> Dict[str, Any]:
    final = RAG_GRAPH.invoke({
        "question": question,
        "history": history or [],
        "collection": collection,
        "source_filter": source_filter,
        "error": None,
    })
    return {
        "answer": final.get("answer", ""),
        "sources": final.get("sources", []),
        "error": final.get("error"),
        "chunks_used": len(final.get("retrieved_chunks", [])),
    }
