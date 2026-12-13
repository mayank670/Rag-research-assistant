"""
Summarizer Utility
Builds a representative sample of chunks across all documents and summarizes it with Gemini.
"""

import logging
from typing import List, Dict, Any

from utils.llm import generate
from utils.retriever import build_summary_prompt

logger = logging.getLogger(__name__)


def _sample_evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def generate_summary(collection, doc_names: List[str], max_chunks: int = 40) -> Dict[str, Any]:
    """Summarize uploaded documents using chunks sampled evenly from every document."""
    if not doc_names:
        return {"error": "No documents available to summarize."}

    try:
        per_doc = max(4, max_chunks // len(doc_names))
        context_parts = []
        total_used = 0
        for name in doc_names:
            res = collection.get(where={"source": name}, include=["documents", "metadatas"])
            rows = sorted(zip(res["documents"], res["metadatas"]), key=lambda r: r[1].get("chunk_index", 0))
            for doc, meta in _sample_evenly(rows, per_doc):
                context_parts.append(f"[{name}, p.{meta.get('page', '?')}]\n{doc}")
                total_used += 1

        if not context_parts:
            return {"error": "No content found in the document store."}

        summary = generate(build_summary_prompt("\n\n".join(context_parts), doc_names), temperature=0.3)
        return {"summary": summary, "documents": doc_names, "chunks_used": total_used}

    except Exception as e:
        logger.exception("Summary generation failed")
        return {"error": f"Summary generation failed: {e}"}
