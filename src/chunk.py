"""Chunking strategies for documents."""
from __future__ import annotations

from typing import List, Dict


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


def chunk_documents(docs: List[Dict], size: int = 500, overlap: int = 50) -> List[Dict]:
    out = []
    for d in docs:
        for i, c in enumerate(chunk_fixed(d["text"], size, overlap)):
            out.append({"id": f"{d['id']}_{i}", "source": d["source"], "text": c})
    return out
