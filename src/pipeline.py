"""End-to-end RAG pipeline with legal-aware options."""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Optional

from .ingest import load_directory, load_file
from .chunk import chunk_documents
from .legal_chunk import chunk_documents_legal
from .embed import Embedder
from .store import VectorStore
from .retrieve import Retriever
from .generate import Generator


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        generator: Generator | None = None,
        chunk_size: int = 500,
        overlap: int = 50,
        legal_mode: bool = False,
        status_filter: Optional[str] = None,
        language: str = "id",
    ):
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()
        self.generator = generator or Generator(
            model="qwen/qwen3.8-27b", provider="groq",
            legal_mode=legal_mode, language=language,
        )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.legal_mode = legal_mode
        self.status_filter = status_filter
        self.language = language

    def ingest(
        self,
        source,
        chunk_size: int | None = None,
        overlap: int | None = None,
        strategy: str = "legal",
    ) -> int:
        p = Path(source)
        docs = load_directory(p) if p.is_dir() else load_file(p)

        if self.legal_mode or strategy == "legal":
            chunks = chunk_documents_legal(
                docs, size=chunk_size if chunk_size is not None else self.chunk_size,
                overlap=overlap if overlap is not None else self.overlap,
            )
        else:
            chunks = chunk_documents(
                docs,
                size=chunk_size if chunk_size is not None else self.chunk_size,
                overlap=overlap if overlap is not None else self.overlap,
                strategy=strategy,
            )

        # Collect rich metadata from legal chunks if available
        metadatas = [c.get("metadata", {}) for c in chunks]

        embs = self.embedder.encode([c["text"] for c in chunks])
        self.store.add(chunks, embs, metadatas=metadatas)
        return len(chunks)

    def ask(
        self,
        question: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Merge user filter with pipeline-level status_filter
        merged_filter = {}
        if self.status_filter:
            merged_filter["status"] = self.status_filter
        if filter_metadata:
            merged_filter.update(filter_metadata)

        retriever = Retriever(self.embedder, self.store)
        ctx = retriever.retrieve(question, top_k=top_k, filter_metadata=merged_filter or None)
        answer = self.generator.generate(question, ctx)
        return {"question": question, "answer": answer, "contexts": ctx}
