from src.chunk import chunk_fixed, chunk_documents


def test_chunk_fixed_basic():
    text = "a" * 1200
    chunks = chunk_fixed(text, size=500, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(chunks[:1]) == text[:500]


def test_chunk_fixed_no_overlap_edge():
    text = "abcdef"
    assert chunk_fixed(text, size=3, overlap=0) == ["abc", "def"]


def test_chunk_documents():
    docs = [{"id": "d1", "source": "x.txt", "text": "hello " * 200}]
    out = chunk_documents(docs, size=100, overlap=10)
    assert len(out) > 1
    assert all("source" in c and "id" in c for c in out)
