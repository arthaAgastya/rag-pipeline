"""FastAPI serving layer for the RAG pipeline.

Run with:

    pip install fastapi uvicorn
    uvicorn src.api:app --reload --port 8000

Endpoints:
- POST /ingest   — ingest a directory or file of .txt/.md docs
- POST /ask      — ask a question (returns answer + sources)
- GET  /health   — liveness check
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .embed import Embedder
from .generate import Generator
from .pipeline import RAGPipeline
from .store import VectorStore

app = FastAPI(title="RAG Pipeline API", version="0.1.0")

# A single shared pipeline instance for the demo. In production, scope this
# per-user/per-session and persist the VectorStore to disk.
_pipeline: Optional[RAGPipeline] = None


def get_pipeline(
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    llm_model: str = "qwen/qwen3.8-27b",
    llm_provider: str = "groq",
) -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(
            embedder=Embedder(model=embed_model),
            store=VectorStore(),
            generator=Generator(model=llm_model, provider=llm_provider),
        )
    return _pipeline


class IngestRequest(BaseModel):
    source: str
    chunk_size: int = 500
    overlap: int = 50
    strategy: str = "fixed"


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class AskResponse(BaseModel):
    question: str
    answer: str
    contexts: List[Dict[str, Any]]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> Dict[str, Any]:
    from pathlib import Path

    pipe = get_pipeline()
    try:
        n = pipe.ingest(
            req.source,
            chunk_size=req.chunk_size,
            overlap=req.overlap,
            strategy=req.strategy,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ingested_chunks": n, "source": req.source}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    pipe = get_pipeline()
    try:
        res = pipe.ask(req.question, top_k=req.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return AskResponse(
        question=res["question"],
        answer=res["answer"],
        contexts=res["contexts"],
    )
