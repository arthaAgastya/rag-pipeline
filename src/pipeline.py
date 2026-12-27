"""End-to-end RAG pipeline."""
from __future__ import annotations

from typing import List, Dict, Any

from .ingest import load_directory, load_file
from .chunk import chunk_documents
from .embed import Embedder
from .store import VectorStore
from .retrieve import Retriever
from .generate import Generator


class RAGPipeline:
    def __init__(self, embedder: Embedder | None = None, store: VectorStore | None = None,
                 generator: Generator | None = None, chunk_size: int = 500, overlap: int = 50):
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()
        self.generator = generator or Generator(model="qwen/qwen3.8-27b", provider="groq")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def ingest(
        self,
        source,
        chunk_size: int | None = None,
        overlap: int | None = None,
        strategy: str = "fixed",
    ) -> int:
        from pathlib import Path

        p = Path(source)
        docs = load_directory(p) if p.is_dir() else load_file(p)
        chunks = chunk_documents(
            docs,
            size=chunk_size if chunk_size is not None else self.chunk_size,
            overlap=overlap if overlap is not None else self.overlap,
            strategy=strategy,
        )
        embs = self.embedder.encode([c["text"] for c in chunks])
        self.store.add(chunks, embs)
        return len(chunks)

    def ask(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        retriever = Retriever(self.embedder, self.store)
        ctx = retriever.retrieve(question, top_k=top_k)
        answer = self.generator.generate(question, ctx)
        return {"question": question, "answer": answer, "contexts": ctx}
