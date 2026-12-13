"""
PDF Loader Utility
Extracts text from PDF files and splits it into overlapping chunks for embedding.
"""

import os
import re
import logging
from typing import List, Dict, Any, Tuple

import pymupdf as fitz

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str) -> Tuple[List[Dict[str, Any]], int]:
    """Return (pages_with_text, total_page_count)."""
    pages = []
    source = os.path.basename(file_path)
    with fitz.open(file_path) as doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password-protected.")
        total = len(doc)
        for i, page in enumerate(doc):
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append({"text": text, "page": i + 1, "source": source})
    logger.info(f"Extracted text from {len(pages)}/{total} pages of {source}")
    return pages, total


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into ~chunk_size pieces, breaking on paragraph/sentence/word boundaries."""
    if len(text) <= chunk_size:
        return [text]

    pieces = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            # Prefer the latest natural break in the second half of the window
            for sep in ("\n\n", ". ", "\n", " "):
                idx = window.rfind(sep, chunk_size // 2)
                if idx != -1:
                    end = start + idx + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        next_start = end - chunk_overlap
        # Align the overlap start to a word boundary
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def chunk_pages(pages: List[Dict[str, Any]], chunk_size: int = 1200, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    chunks = []
    for page in pages:
        for piece in _split_text(page["text"], chunk_size, chunk_overlap):
            chunks.append({
                "text": piece,
                "page": page["page"],
                "source": page["source"],
                "chunk_index": len(chunks),
            })
    logger.info(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


def process_pdf(file_path: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> Tuple[List[Dict[str, Any]], int]:
    """Extract → chunk. Returns (chunks, total_pages)."""
    try:
        pages, total = extract_text_from_pdf(file_path)
    except ValueError:
        raise
    except Exception as e:
        logger.warning(f"Could not open PDF: {e}")
        raise ValueError("This file is damaged or isn't a real PDF.") from e
    if not pages:
        raise ValueError("No text could be extracted. The PDF may be scanned or image-based.")
    return chunk_pages(pages, chunk_size, chunk_overlap), total
