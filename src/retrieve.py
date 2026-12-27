"""Retrieval: dense vector search and hybrid (BM25 + dense) search."""
from __future__ import annotations

from typing import List, Dict, Optional

try:
    from rank_bm25 import BM25Okapi
    _HAS_BM25 = True
except ImportError:
    _HAS_BM25 = False


class Retriever:
    def __init__(self, embedder, store):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5,
                 filter_metadata: Optional[Dict] = None) -> List[Dict]:
        qvec = self.embedder.encode([query])[0]
        return self.store.query(qvec, top_k=top_k, filter_metadata=filter_metadata)


class HybridRetriever:
    """Combine BM25 keyword search with dense vector search.

    Legal queries often rely on exact terms (e.g. "Pasal 21", "PMK 168 Tahun 2023")
    that pure vector search may miss. Hybrid search reranks candidates from both.
    """

    def __init__(self, embedder, store, docs: List[Dict], bm25_weight: float = 0.4,
                 dense_weight: float = 0.6):
        if not _HAS_BM25:
            raise ImportError("rank_bm25 not installed: pip install rank_bm25")
        self.embedder = embedder
        self.store = store
        self.docs = docs
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        tokenized = [d["text"].lower().split() for d in docs]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 5,
                 filter_metadata: Optional[Dict] = None) -> List[Dict]:
        # BM25 scores
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Dense scores
        qvec = self.embedder.encode([query])[0]
        dense_results = self.store.query(qvec, top_k=len(self.docs),
                                         filter_metadata=filter_metadata)

        # Build score maps by doc index
        dense_by_idx: Dict[int, float] = {}
        # We need to map dense results back to doc indices. Store.query returns
        # distance (lower = better). Convert to similarity and match by text.
        doc_by_text = {d["text"]: i for i, d in enumerate(self.docs)}
        for r in dense_results:
            idx = doc_by_text.get(r["text"])
            if idx is not None:
                # distance -> similarity (1 - distance), clamped
                sim = max(0.0, 1.0 - r["distance"])
                dense_by_idx[idx] = sim

        # Combine scores
        combined: List[tuple[int, float]] = []
        for i, d in enumerate(self.docs):
            # Apply metadata filter
            if filter_metadata:
                md = d.get("metadata", {})
                if not all(md.get(k) == v for k, v in filter_metadata.items()):
                    continue
            bm25_norm = bm25_scores[i] / (bm25_scores.max() + 1e-9) if bm25_scores.size else 0.0
            dense_sim = dense_by_idx.get(i, 0.0)
            score = self.bm25_weight * bm25_norm + self.dense_weight * dense_sim
            combined.append((i, score))

        combined.sort(key=lambda x: x[1], reverse=True)
        top = combined[:top_k]
        out = []
        for idx, score in top:
            d = self.docs[idx]
            out.append({
                "text": d["text"],
                "source": d.get("source", ""),
                "distance": 1.0 - score,  # lower = better, for UI compatibility
                "id": d.get("id", ""),
                "metadata": d.get("metadata", {}),
                "hybrid_score": score,
            })
        return out
