"""Tests for legal_chunk.py — Pasal-aware chunking."""
from src.legal_chunk import chunk_legal_documents, chunk_documents_legal, _has_pasal_structure


def test_has_pasal_structure():
    assert _has_pasal_structure("Pasal 1\nIni isi.") is True
    assert _has_pasal_structure("Pasal 2 ayat (1)\nIni isi.") is True
    assert _has_pasal_structure("Ini hanya teks biasa tanpa pasal.") is False


def test_chunk_legal_documents_pasal_aware():
    docs = [
        {
            "id": "doc1",
            "source": "uu_pph.pdf",
            "text": """Undang-Undang Nomor 36 Tahun 2008 tentang Pajak Penghasilan Berlaku
Pasal 21
(1) Pajak yang terhutang bagi Wajib Pajak orang individual dihitung dengan tarif yang terdiri dari...
(2) Tarif progresif sebagaimana dimaksud pada ayat (1).
Penjelasan Pasal 21
Ayat (1) mengatur dasar perhitungan PPh bagi individu.
Pasal 22
Potongan PPh Pasal 22 dilakukan oleh importir...
Penjelasan Pasal 22
Aturan ini mengatur potongan saat impor.""",
        }
    ]
    chunks = chunk_legal_documents(docs)
    assert len(chunks) == 2
    # First chunk should be Pasal 21 with penjelasan
    assert "Pasal 21" in chunks[0]["text"]
    assert "Penjelasan Pasal 21" in chunks[0]["text"]
    assert chunks[0]["metadata"]["pasal"] == "21"
    assert chunks[0]["metadata"]["jenis_aturan"] == "UU"
    assert chunks[0]["metadata"]["tahun"] == "2008"
    # Second chunk should be Pasal 22
    assert "Pasal 22" in chunks[1]["text"]
    assert chunks[1]["metadata"]["pasal"] == "22"


def test_chunk_legal_documents_fallback_no_pasal():
    docs = [
        {
            "id": "doc2",
            "source": "generic.txt",
            "text": "Ini adalah dokumen biasa tanpa struktur Pasal. Hanya teks acak untuk pengujian fallback chunking.",
        }
    ]
    chunks = chunk_legal_documents(docs, size=50, overlap=10)
    assert len(chunks) >= 1
    assert all("source" in c for c in chunks)
    # Should not have legal metadata
    assert "jenis_aturan" not in chunks[0] or chunks[0].get("metadata", {}).get("jenis_aturan", "") == ""


def test_chunk_documents_legal_strategy():
    docs = [
        {
            "id": "doc3",
            "source": "pmk.pdf",
            "text": "Peraturan Menteri Keuangan Nomor 168 Tahun 2023\nPasal 1\nIni adalah pasal pertama.\nPasal 2\nIni adalah pasal kedua.",
        }
    ]
    # Default strategy="legal"
    chunks = chunk_documents_legal(docs)
    assert len(chunks) == 2
    assert chunks[0]["metadata"]["pasal"] == "1"
    assert chunks[1]["metadata"]["pasal"] == "2"

    # Explicit strategy="fixed" should delegate to fixed chunking
    chunks_fixed = chunk_documents_legal(docs, strategy="fixed")
    assert len(chunks_fixed) >= 1
    # Fixed chunks won't have pasal metadata
    assert "metadata" not in chunks_fixed[0] or chunks_fixed[0].get("metadata", {}).get("pasal", "") == ""
