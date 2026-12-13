"""
Retriever Utility
Formats retrieved chunks and builds prompts for the LLM.
"""

from typing import List, Dict, Any

QA_SYSTEM_PROMPT = (
    "You are an expert research assistant. You answer questions strictly using the document "
    "excerpts provided. Cite sources inline as [Source N] matching the excerpt labels. If the "
    "excerpts do not contain the answer, say so plainly instead of guessing. Use clear Markdown "
    "(short paragraphs, bullet lists, bold for key terms)."
)


def format_context_for_prompt(chunks: List[Dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(
        f"[Source {i}: {c['source']}, page {c['page']}]\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


def format_sources_for_display(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Citations for the UI; index matches the [Source N] label in the prompt."""
    sources = []
    for i, c in enumerate(chunks, 1):
        text = c["text"]
        sources.append({
            "index": i,
            "source": c["source"],
            "page": c["page"],
            "relevance": c.get("relevance_score", 0),
            "snippet": text[:240] + "…" if len(text) > 240 else text,
        })
    return sources


def format_history(history: List[Dict[str, str]], max_turns: int = 6) -> str:
    lines = []
    for m in history[-max_turns:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = str(m.get("content", ""))[:1500]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_search_query_prompt(question: str, history: List[Dict[str, str]]) -> str:
    """Rewrite a follow-up question into a standalone search query."""
    return f"""Given the conversation below and a follow-up question, rewrite the follow-up as a single standalone search query that contains all necessary context. Output only the query.

CONVERSATION:
{format_history(history)}

FOLLOW-UP QUESTION: {question}

STANDALONE QUERY:"""


def build_qa_prompt(question: str, context: str, history: List[Dict[str, str]] | None = None) -> str:
    history_block = f"\nRECENT CONVERSATION:\n{format_history(history)}\n" if history else ""
    return f"""DOCUMENT EXCERPTS:
{context}
{history_block}
QUESTION:
{question}

Answer using only the excerpts above, citing [Source N] where relevant."""


def build_summary_prompt(context: str, doc_names: List[str]) -> str:
    return f"""You are an expert research analyst. Analyze the following excerpts and write a structured summary.

DOCUMENTS: {", ".join(doc_names)}

CONTENT:
{context}

Use these exact sections:

## Executive Summary
(2-3 sentences on what the document(s) are about and their purpose)

## Key Topics
(Bullet points of the main subjects or themes)

## Important Findings
(The most significant facts, results, conclusions, or arguments)

## Methodology
(How the research/analysis was done — omit this section if not applicable)

## Conclusion
(Main takeaways and implications)

Base everything strictly on the provided content."""
