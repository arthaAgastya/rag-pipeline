"""Convert PDF documents to plain text for RAG ingestion.

Usage:

    python -m src.pdf_to_txt ./downloads/*.pdf --out-dir ./data/laws
    python -m src.pdf_to_txt ./downloads/*.pdf --out-dir ./data/laws --overwrite

Requires: pip install pypdf pdfplumber
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except ImportError:
    pdfplumber = None  # type: ignore
    _HAS_PDFPLUMBER = False

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader  # type: ignore


def extract_pypdf(pdf_path: Path) -> str:
    """Extract text using PyPDF2/pypdf."""
    reader = PdfReader(str(pdf_path))
    pages: List[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_pdfplumber(pdf_path: Path) -> str:
    """Extract text using pdfplumber (better for tables/layout)."""
    if not _HAS_PDFPLUMBER:
        raise ImportError("pdfplumber not installed; pip install pdfplumber")

    texts: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n".join(texts)


def pdf_to_text(pdf_path: Path, method: str = "pypdf") -> str:
    if method == "pdfplumber":
        return extract_pdfplumber(pdf_path)
    return extract_pypdf(pdf_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF files to plain text")
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF file(s) to convert")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/laws"),
        help="Output directory for .txt files (default: data/laws)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="pypdf",
        choices=["pypdf", "pdfplumber"],
        help="Extraction method (default: pypdf)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .txt files",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in args.pdfs:
        if not pdf_path.exists():
            print(f"[skip] {pdf_path}: file not found", file=sys.stderr)
            continue
        if pdf_path.suffix.lower() != ".pdf":
            print(f"[skip] {pdf_path}: not a PDF", file=sys.stderr)
            continue

        out_path = args.out_dir / f"{pdf_path.stem}.txt"

        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path}: already exists (use --overwrite)")
            continue

        try:
            text = pdf_to_text(pdf_path, method=args.method)
            out_path.write_text(text, encoding="utf-8")
            print(f"[ok] {pdf_path} -> {out_path} ({len(text)} chars)")
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {pdf_path}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
