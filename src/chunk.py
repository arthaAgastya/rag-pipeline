"""Chunking strategies for documents."""
from __future__ import annotations

import re
from typing import List, Dict


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_fixed(text: str, size: int = 500, overlap: int = 50) -> List[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be < size")
    chunks, start = [], 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start += size - overlap
    return chunks


def chunk_sentences(text: str, size: int = 500, overlap: int = 50) -> List[str]:
    """Chunk text while keeping sentences intact.

    Splits on sentence boundaries first, then greedily packs whole sentences
    into chunks of at most ``size`` characters. Consecutive chunks overlap by
    approximately ``overlap`` characters (carried over as whole trailing
    sentences). Falls back to :func:`chunk_fixed` for any single sentence
    longer than ``size``.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be < size")

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return []

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(" ".join(current))
        current = []
        current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if sent_len > size:
            # Single sentence too long: flush current, then fixed-chunk it.
            flush()
            chunks.extend(chunk_fixed(sent, size=size, overlap=overlap))
            continue
        if current_len + sent_len + (1 if current else 0) > size and current:
            flush()
        current.append(sent)
        current_len += sent_len + (1 if len(current) > 1 else 0)
    flush()

    # Apply character-level overlap between consecutive chunks.
    if overlap > 0 and len(chunks) > 1:
        overlapped: List[str] = []
        for i, c in enumerate(chunks):
            if i == 0:
                overlapped.append(c)
                continue
            prev = overlapped[-1]
            tail = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append(tail + " " + c if not c.startswith(tail) else c)
        chunks = overlapped

    return chunks


def chunk_documents(
    docs: List[Dict], size: int = 500, overlap: int = 50, strategy: str = "fixed"
) -> List[Dict]:
    out = []
    for d in docs:
        if strategy == "sentences":
            chunks = chunk_sentences(d["text"], size=size, overlap=overlap)
        else:
            chunks = chunk_fixed(d["text"], size=size, overlap=overlap)
        for i, c in enumerate(chunks):
            out.append({"id": f"{d['id']}_{i}", "source": d["source"], "text": c})
    return out
