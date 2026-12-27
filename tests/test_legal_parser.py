"""Tests for legal_parser.py — Indonesian legal document parsing."""
import pytest
from src.legal_parser import (
    clean_text,
    extract_metadata,
    parse_legal_document,
    document_to_chunks,
    LegalDocument,
    LegalMetadata,
    Pasal,
    Ayat,
)


def test_clean_text_strips_headers():
    text = "SALINAN\nMENTERI KEUANGAN REPUBLIK INDONESIA\nHalaman 1\n\nPasal 1\nIni isi pasal 1.\n\nPage 2\n"
    cleaned = clean_text(text)
    assert "SALINAN" not in cleaned
    assert "MENTERI KEUANGAN" not in cleaned
    assert "Halaman 1" not in cleaned
    assert "Page 2" not in cleaned
    assert "Pasal 1" in cleaned
    assert "Ini isi pasal 1." in cleaned


def test_extract_metadata_uu():
    text = "Undang-Undang Nomor 36 Tahun 2008 tentang Pajak Penghasilan Berlaku"
    md = extract_metadata(text, sumber="test.txt")
    assert md.jenis_aturan == "UU"
    assert md.nomor == "36"
    assert md.tahun == 2008
    assert md.status == "Berlaku"
    assert md.sumber == "test.txt"


def test_extract_metadata_pmk():
    text = "Peraturan Menteri Keuangan Nomor 168 Tahun 2023 tentang PPh Dicabut"
    md = extract_metadata(text, sumber="pmk.pdf")
    assert md.jenis_aturan == "PMK"
    assert md.nomor == "168"
    assert md.tahun == 2023
    assert md.status == "Dicabut"


def test_parse_legal_document_single_pasal():
    text = """Undang-Undang Nomor 36 Tahun 2008
Pasal 1
Dalam Undang-Undang ini yang dimaksud dengan:
(1) Pajak adalah sumbangsih wajib...
(2) Wajib Pajak adalah orang atau badan...
Penjelasan Pasal 1
Ayat (1) menjelaskan definisi pajak secara umum."""
    doc = parse_legal_document(text, sumber="test.txt")
    assert doc.metadata.jenis_aturan == "UU"
    assert doc.metadata.nomor == "36"
    assert doc.metadata.tahun == 2008
    assert len(doc.pasal) == 1
    p = doc.pasal[0]
    assert p.nomor == "1"
    assert "Dalam Undang-Undang ini yang dimaksud dengan:" in p.teks
    assert len(p.ayat) == 2
    assert p.ayat[0].nomor == "1"
    assert "Pajak adalah sumbangsih wajib" in p.ayat[0].teks
    assert p.ayat[1].nomor == "2"
    assert "Wajib Pajak adalah orang atau badan" in p.ayat[1].teks
    assert p.penjelasan is not None
    assert "definisi pajak" in p.penjelasan


def test_parse_legal_document_multiple_pasal():
    text = """Undang-Undang Nomor 7 Tahun 2021
Pasal 2
Objek PPh adalah seluruh penghasilan.
Pasal 3
(1) Penghasilan terdiri dari...
(2) Yang tidak termasuk objek adalah...
Pasal 4
Tarif PPh adalah 22 persen."""
    doc = parse_legal_document(text)
    assert len(doc.pasal) == 3
    assert doc.pasal[0].nomor == "2"
    assert doc.pasal[1].nomor == "3"
    assert doc.pasal[1].ayat[0].nomor == "1"
    assert doc.pasal[1].ayat[1].nomor == "2"
    assert doc.pasal[2].nomor == "4"


def test_document_to_chunks_metadata():
    text = """Undang-Undang Nomor 36 Tahun 2008 tentang PPh Berlaku
Pasal 21
(1) Pajak yang terhutang bagi Wajib Pajak orang individual dihitung dengan tarif...
(2) Tarif sebagaimana dimaksud pada ayat (1) adalah progresif.
Penjelasan Pasal 21
Ayat (1) mengatur cara perhitungan PPh untuk orang individu."""
    doc = parse_legal_document(text, sumber="uu_pph.pdf")
    chunks = document_to_chunks(doc)
    assert len(chunks) == 1
    c = chunks[0]
    assert "Pasal 21" in c["text"]
    assert "Pajak yang terhutang" in c["text"]
    assert "Penjelasan Pasal 21" in c["text"]
    md = c["metadata"]
    assert md["jenis_aturan"] == "UU"
    assert md["nomor"] == "36"
    assert md["tahun"] == "2008"
    assert md["pasal"] == "21"
    assert md["status"] == "Berlaku"
    assert md["citation"] == "UU Nomor 36 Tahun 2008"


def test_document_to_chunks_no_penalty_on_empty():
    doc = LegalDocument(metadata=LegalMetadata(), pasal=[])
    chunks = document_to_chunks(doc)
    assert chunks == []
