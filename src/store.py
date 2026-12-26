"""Vector store (ChromaDB) with in-memory fallback."""
from __future__ import annotations

from typing import List, Dict, Optional

try:
    import chromadb
    _HAS_CHROMA = True
except ImportError:
    _HAS_CHROMA = False


class VectorStore:
    def __init__(self, persist_dir: Optional[str] = None, collection: str = "rag"):
        self.persist_dir = persist_dir
        self.collection_name = collection
        self._client = None
        self._coll = None
        self._docs: List[Dict] = []  # in-memory fallback

    def _ensure(self):
        if _HAS_CHROMA and self._coll is None:
            self._client = chromadb.PersistentClient(path=self.persist_dir) if self.persist_dir else chromadb.Client()
            self._coll = self._client.get_or_create_collection(self.collection_name)

    def add(self, docs: List[Dict], embeddings: List[List[float]]):
        if _HAS_CHROMA:
            self._ensure()
            self._coll.add(
                ids=[d["id"] for d in docs],
                documents=[d["text"] for d in docs],
                metadatas=[{"source": d["source"]} for d in docs],
                embeddings=embeddings,
            )
        else:
            for d, e in zip(docs, embeddings):
                self._docs.append({**d, "embedding": e})

    def query(self, embedding: List[float], top_k: int = 5) -> List[Dict]:
        if _HAS_CHROMA:
            self._ensure()
            res = self._coll.query(query_embeddings=[embedding], n_results=top_k)
            out = []
            for i, doc in enumerate(res["documents"][0]):
                out.append({"text": doc, "source": res["metadatas"][0][i]["source"],
                            "distance": res["distances"][0][i]})
            return out
        # cosine fallback
        import math
        def cos(a, b):
            dot = sum(x*y for x, y in zip(a, b))
            na = math.sqrt(sum(x*x for x in a))
            nb = math.sqrt(sum(x*x for x in b))
            return dot / (na*nb + 1e-9)
        ranked = sorted(self._docs, key=lambda d: cos(embedding, d["embedding"]), reverse=True)
        return [{"text": d["text"], "source": d["source"], "distance": 1 - cos(embedding, d["embedding"])}
                for d in ranked[:top_k]]
