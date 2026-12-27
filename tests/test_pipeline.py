"""Tests for the RAG pipeline orchestrator."""
import tempfile
from pathlib import Path

from src.pipeline import RAGPipeline
from src.store import VectorStore


class FakeEmbedder:
    def __init__(self, vec):
        self.vec = vec
        self.called = False

    def encode(self, texts):
        self.called = True
        return [self.vec] * len(texts)


class FakeStore:
    def __init__(self):
        self.added = None
        self.query_result = [{"text": "ctx1", "source": "s1", "distance": 0.1}]

    def add(self, docs, embeddings, metadatas=None):
        self.added = (docs, embeddings, metadatas)

    def query(self, embedding, top_k=5, filter_metadata=None):
        return self.query_result


class FakeGenerator:
    def __init__(self, answer="mock answer"):
        self.answer = answer
        self.called = False

    def generate(self, question, contexts):
        self.called = True
        self.last_question = question
        self.last_contexts = contexts
        return self.answer


def test_pipeline_ingest_and_ask():
    embedder = FakeEmbedder([0.5, 0.5])
    store = FakeStore()
    generator = FakeGenerator()
    pipe = RAGPipeline(embedder=embedder, store=store, generator=generator)

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "doc.txt"
        p.write_text("hello world foo bar baz qux quux corge", encoding="utf-8")
        n = pipe.ingest(str(p), chunk_size=10, overlap=2)

    assert n >= 1
    assert embedder.called
    assert store.added is not None
    assert len(store.added[0]) == n
    assert len(store.added[1]) == n

    res = pipe.ask("what is foo?", top_k=3)
    assert generator.called
    assert res["question"] == "what is foo?"
    assert res["answer"] == "mock answer"
    assert len(res["contexts"]) == 1
    assert res["contexts"][0]["text"] == "ctx1"


def test_pipeline_default_components_instantiate():
    # Confirms constructor doesn't crash; deps lazy-load only on use.
    pipe = RAGPipeline()
    assert pipe.embedder is not None
    assert pipe.store is not None
    assert pipe.generator is not None


def test_pipeline_ingest_nonexistent_path():
    pipe = RAGPipeline(embedder=FakeEmbedder([0.0]), store=FakeStore(), generator=FakeGenerator())
    try:
        pipe.ingest("/nonexistent/path.txt")
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised
