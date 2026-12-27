"""Vector store (ChromaDB) with in-memory fallback, supporting metadata filtering."""
from __future__ import annotations

from typing import List, Dict, Optional, Any

try:
    import chromadb
    _HAS_CHROMA = True
except ImportError:
    _HAS_CHROMA = False


def _match_metadata(doc_meta: Dict[str, Any], filter_meta: Dict[str, Any]) -> bool:
    """Return True if doc_meta matches all key/value pairs in filter_meta."""
    for k, v in filter_meta.items():
        if k not in doc_meta:
            return False
        if doc_meta[k] != v:
            return False
    return True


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

    def add(
        self,
        docs: List[Dict],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict]] = None,
    ):
        if _HAS_CHROMA:
            self._ensure()
            meta_list = metadatas or [{"source": d.get("source", "")} for d in docs]
            self._coll.add(
                ids=[d["id"] for d in docs],
                documents=[d["text"] for d in docs],
                metadatas=meta_list,
                embeddings=embeddings,
            )
        else:
            for d, e in zip(docs, embeddings):
                meta = {}
                if metadatas:
                    meta = metadatas[docs.index(d)] if d in docs else {}
                self._docs.append({**d, "embedding": e, "_metadata": meta})

    def query(
        self,
        embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        if _HAS_CHROMA:
            self._ensure()
            where = filter_metadata if filter_metadata else None
            res = self._coll.query(
                query_embeddings=[embedding], n_results=top_k, where=where
            )
            out = []
            docs_list = res.get("documents", [[]])[0]
            metas_list = res.get("metadatas", [[]])[0]
            dists_list = res.get("distances", [[]])[0]
            ids_list = res.get("ids", [[]])[0]
            for i, doc in enumerate(docs_list):
                out.append({
                    "text": doc,
                    "source": metas_list[i].get("source", "") if i < len(metas_list) else "",
                    "distance": dists_list[i] if i < len(dists_list) else 0.0,
                    "id": ids_list[i] if i < len(ids_list) else "",
                    "metadata": metas_list[i] if i < len(metas_list) else {},
                })
            return out

        # Cosine fallback with optional metadata pre-filtering
        import math

        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return dot / (na * nb + 1e-9)

        candidates = self._docs
        if filter_metadata:
            candidates = [
                d for d in candidates
                if _match_metadata(d.get("_metadata", {}), filter_metadata)
            ]
        ranked = sorted(candidates, key=lambda d: cos(embedding, d["embedding"]), reverse=True)
        out = []
        for d in ranked[:top_k]:
            out.append({
                "text": d["text"],
                "source": d.get("source", ""),
                "distance": 1 - cos(embedding, d["embedding"]),
                "id": d.get("id", ""),
                "metadata": d.get("_metadata", {}),
            })
        return out
