"""Tests for retrieval."""
from src.retrieve import Retriever


class FakeEmbedder:
    def __init__(self, vec):
        self.vec = vec

    def encode(self, texts):
        return [self.vec] * len(texts)


class FakeStore:
    def __init__(self, results):
        self.results = results

    def query(self, embedding, top_k=5, filter_metadata=None):
        return self.results[:top_k]


def test_retrieve_passes_query_vector():
    store = FakeStore(
        [{"text": "t1", "source": "s1", "distance": 0.1},
         {"text": "t2", "source": "s2", "distance": 0.2}]
    )
    retriever = Retriever(FakeEmbedder([1.0, 0.0]), store)
    res = retriever.retrieve("hello world", top_k=2)
    assert len(res) == 2
    assert res[0]["text"] == "t1"


def test_retrieve_top_k_respected():
    store = FakeStore(
        [{"text": f"t{i}", "source": f"s{i}", "distance": i * 0.1} for i in range(5)]
    )
    retriever = Retriever(FakeEmbedder([0.0, 1.0]), store)
    res = retriever.retrieve("q", top_k=2)
    assert len(res) == 2
