"""
Gemini client wrapper (google-genai SDK).
Centralises model names, the API client, batched embeddings and retries.
"""

import os
import time
import logging
from functools import lru_cache
from typing import List

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBED_BATCH_SIZE = 100  # API limit per batch request


def api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    key = api_key()
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")
    return genai.Client(api_key=key)


def _with_retry(fn, *args, retries: int = 3, **kwargs):
    """Retry transient API failures (rate limits / 5xx) with exponential backoff."""
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            transient = any(code in msg for code in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if not transient or attempt == retries - 1:
                raise
            wait = 2 ** attempt * 2
            logger.warning(f"Transient Gemini error ({msg[:120]}), retrying in {wait}s")
            time.sleep(wait)


def embed_texts(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    """Embed many texts using batched requests."""
    client = get_client()
    vectors: List[List[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        result = _with_retry(
            client.models.embed_content,
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


def embed_query(query: str) -> List[float]:
    return embed_texts([query], task_type="RETRIEVAL_QUERY")[0]


def generate(prompt: str, temperature: float = 0.2, max_tokens: int = 8192, system: str | None = None) -> str:
    """Generate text with Gemini."""
    client = get_client()
    response = _with_retry(
        client.models.generate_content,
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system,
        ),
    )
    text = response.text
    if not text:
        raise RuntimeError("Gemini returned an empty response (it may have been blocked by safety filters).")
    return text
