"""
Vector store utilities
Embeds chunks with Gemini and manages the ChromaDB collection.
"""

import os
import logging
import hashlib
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

from utils.llm import embed_texts, embed_query, EMBEDDING_MODEL, EMBEDDING_DIM

logger = logging.getLogger(__name__)

# Collection name is tied to the embedding model + dimension, so vectors created
# with an older/different model are never mixed with new ones.
COLLECTION_NAME = "docs_" + hashlib.md5(f"{EMBEDDING_MODEL}:{EMBEDDING_DIM}".encode()).hexdigest()[:10]


def get_chroma_client(persist_dir: str) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client (telemetry disabled)."""
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))


def get_or_create_collection(client: chromadb.ClientAPI) -> chromadb.Collection:
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def store_chunks(chunks: List[Dict[str, Any]], collection: chromadb.Collection, source_name: str, total_pages: int) -> int:
    """Embed (in batches) and store chunks, replacing any previous version. Returns number stored."""
    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    # Embed first (slow, network), then swap old → new quickly so the document
    # never disappears while a re-upload is in progress.
    embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    collection.delete(where={"source": source_name})
    collection.add(
        ids=[f"{source_name}::{c['chunk_index']}" for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"source": source_name, "page": c["page"], "chunk_index": c["chunk_index"], "total_pages": total_pages}
            for c in chunks
        ],
    )
    logger.info(f"Stored {len(chunks)} chunks for '{source_name}'")
    return len(chunks)


def retrieve_relevant_chunks(
    query: str,
    collection: chromadb.Collection,
    n_results: int = 6,
    source_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Semantic search for the top-n chunks most similar to the query."""
    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(n_results, count),
        where={"source": source_filter} if source_filter else None,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    if results and results["documents"]:
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            chunks.append({
                "text": doc,
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page", "?"),
                "relevance_score": round(1 - dist, 3),  # cosine similarity
            })
    return chunks


def list_documents(collection: chromadb.Collection) -> List[Dict[str, Any]]:
    """Rebuild the document registry from the vector store's metadata."""
    if collection.count() == 0:
        return []
    metas = collection.get(include=["metadatas"])["metadatas"]
    docs: Dict[str, Dict[str, Any]] = {}
    for m in metas:
        name = m.get("source", "Unknown")
        d = docs.setdefault(name, {"filename": name, "chunks": 0, "pages": 0})
        d["chunks"] += 1
        d["pages"] = max(d["pages"], m.get("total_pages") or m.get("page") or 0)
    return sorted(docs.values(), key=lambda d: d["filename"].lower())


def delete_source_documents(collection: chromadb.Collection, source_name: str) -> None:
    collection.delete(where={"source": source_name})
    logger.info(f"Deleted chunks for '{source_name}'")
