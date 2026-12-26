"""Retrieval: embed query and fetch top-k from store."""
from __future__ import annotations

from typing import List, Dict


class Retriever:
    def __init__(self, embedder, store):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        qvec = self.embedder.encode([query])[0]
        return self.store.query(qvec, top_k=top_k)
