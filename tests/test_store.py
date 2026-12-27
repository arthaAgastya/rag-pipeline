"""Tests for in-memory vector store fallback."""
import math
import pytest

from src.store import VectorStore


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


def test_store_add_and_query_inmemory():
    store = VectorStore()
    docs = [
        {"id": "d1", "source": "a.txt", "text": "apple banana"},
        {"id": "d2", "source": "b.txt", "text": "carrot daikon"},
        {"id": "d3", "source": "c.txt", "text": "apple carrot"},
    ]
    embs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.707, 0.707, 0.0],
    ]
    store.add(docs, embs)
    results = store.query([1.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    # Closest to [1,0,0] should be d1 (exact) then d3 (0.707)
    assert results[0]["text"] == "apple banana"
    assert results[0]["source"] == "a.txt"
    assert results[1]["text"] == "apple carrot"
    assert results[1]["source"] == "c.txt"


def test_store_query_empty():
    store = VectorStore()
    assert store.query([1.0, 0.0], top_k=5) == []


def test_store_distance_metric():
    store = VectorStore()
    docs = [{"id": "d1", "source": "x.txt", "text": "hello world"}]
    store.add(docs, [[1.0, 0.0]])
    res = store.query([1.0, 0.0], top_k=1)
    assert abs(res[0]["distance"]) < 1e-6  # identical vector -> distance ~0

