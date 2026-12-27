"""Tests for pdf_to_txt (mocked PDF extraction)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import src.pdf_to_txt as ptt


def test_extract_pypdf_with_mock():
    mock_reader = MagicMock()
    mock_page1 = MagicMock()
    mock_page1.extract_text.return_value = "Halaman satu."
    mock_page2 = MagicMock()
    mock_page2.extract_text.return_value = "Halaman dua."
    mock_reader.pages = [mock_page1, mock_page2]

    with patch.object(ptt, "PdfReader", return_value=mock_reader):
        text = ptt.extract_pypdf(Path("fake.pdf"))
        assert "Halaman satu." in text
        assert "Halaman dua." in text


def test_pdf_to_text_uses_pypdf_by_default():
    mock_reader = MagicMock()
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Isi dokumen pajak."
    mock_reader.pages = [mock_page]

    with patch.object(ptt, "PdfReader", return_value=mock_reader):
        text = ptt.pdf_to_text(Path("fake.pdf"), method="pypdf")
        assert "Isi dokumen pajak." in text


def test_pdf_to_text_pdfplumber_missing():
    with patch.object(ptt, "pdfplumber", None):
        with patch.object(ptt, "_HAS_PDFPLUMBER", False):
            try:
                ptt.pdf_to_text(Path("fake.pdf"), method="pdfplumber")
                raised = False
            except ImportError:
                raised = True
            assert raised
