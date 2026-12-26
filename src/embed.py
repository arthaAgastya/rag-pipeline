"""Embedding with sentence-transformers (or any callable)."""
from __future__ import annotations

from typing import List, Callable, Optional

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model: str = DEFAULT_MODEL, fn: Optional[Callable[[List[str]], List[List[float]]]] = None):
        self.model = model
        self._fn = fn
        self._st = None

    def _load(self):
        if self._fn is None and self._st is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.model)
            except ImportError as e:
                raise RuntimeError("sentence-transformers not installed; pass fn= or install it") from e

    def encode(self, texts: List[str]) -> List[List[float]]:
        self._load()
        if self._fn is not None:
            return self._fn(texts)
        return self._st.encode(texts, normalize_embeddings=True).tolist()
