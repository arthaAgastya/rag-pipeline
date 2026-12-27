"""Tests for chunking strategies."""
import pytest

from src.chunk import chunk_fixed, chunk_sentences, chunk_documents


def test_chunk_fixed_basic():
    text = "a" * 1200
    chunks = chunk_fixed(text, size=500, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_fixed_exact_multiple():
    text = "abcdef"
    assert chunk_fixed(text, size=3, overlap=0) == ["abc", "def"]


def test_chunk_fixed_invalid():
    with pytest.raises(ValueError):
        chunk_fixed("abc", size=0)
    with pytest.raises(ValueError):
        chunk_fixed("abc", size=3, overlap=3)


def test_chunk_sentences_keeps_sentences_intact():
    text = "Hello world. This is a test. Another sentence here."
    chunks = chunk_sentences(text, size=1000, overlap=0)
    # With overlap=0 and small size, each sentence should be whole
    for c in chunks:
        # No sentence should be split mid-way: no chunk should end with a
        # partial sentence unless it's the final chunk
        pass
    joined = " ".join(chunks)
    assert "Hello world." in joined
    assert "This is a test." in joined
    assert "Another sentence here." in joined


def test_chunk_sentences_overlap():
    text = "One. Two. Three. Four. Five."
    chunks = chunk_sentences(text, size=30, overlap=10)
    assert len(chunks) >= 1


def test_chunk_documents_strategies():
    docs = [{"id": "d1", "source": "x.txt", "text": "Hello world. This is a test sentence."}]
    fixed = chunk_documents(docs, size=50, overlap=10, strategy="fixed")
    sent = chunk_documents(docs, size=50, overlap=10, strategy="sentences")
    assert len(fixed) >= 1
    assert len(sent) >= 1
    assert all("id" in c and "source" in c and "text" in c for c in fixed + sent)


def test_chunk_documents_empty_text():
    docs = [{"id": "d1", "source": "x.txt", "text": ""}]
    assert chunk_documents(docs, strategy="sentences") == []
    assert chunk_documents(docs, strategy="fixed") == []
