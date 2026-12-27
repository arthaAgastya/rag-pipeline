"""Structure-aware chunking for Indonesian legal documents.

Chunks at the Pasal (Article) level instead of blind fixed-size splits,
preserving Ayat clauses and linking Penjelasan (elucidation). Falls back
to fixed-size chunking when no Pasal structure is detected.
"""
from __future__ import annotations

from typing import List, Dict

from .legal_parser import parse_legal_document, document_to_chunks, clean_text
from .chunk import chunk_fixed, chunk_documents


def _has_pasal_structure(text: str) -> bool:
    """Return True if the text contains at least one 'Pasal N' marker."""
    import re
    return bool(re.search(r"\bPasal\s+\d+", text, re.IGNORECASE))


def chunk_legal_documents(
    docs: List[Dict], size: int = 500, overlap: int = 50
) -> List[Dict]:
    """Chunk documents using Pasal-level structure-aware splitting.

    For each document:
      1. Try to parse as an Indonesian legal document (UU/PP/PMK/PER/SE).
      2. If Pasal structure found, emit one chunk per Pasal with full
         Ayat clauses and linked Penjelasan, plus rich metadata.
      3. If no Pasal structure, fall back to fixed-size chunking.

    Parameters mirror :func:`chunk_documents` for drop-in compatibility,
    though size/overlap are only used for the fixed-size fallback.
    """
    out: List[Dict] = []
    for d in docs:
        text = d.get("text", "")
        source = d.get("source", "")
        doc_id = d.get("id", "")

        if _has_pasal_structure(text):
            try:
                parsed = parse_legal_document(text, sumber=source)
                chunks = document_to_chunks(parsed)
                # Preserve original source/id and add fallback metadata
                for c in chunks:
                    c["source"] = source
                    c["id"] = f"{doc_id}_{c['id']}"
                    c["metadata"].setdefault("source", source)
                out.extend(chunks)
                continue
            except Exception:
                # Fall through to fixed-size fallback
                pass

        # Fallback: fixed-size chunking
        fallback_chunks = chunk_documents(
            [{"id": doc_id, "source": source, "text": text}],
            size=size,
            overlap=overlap,
            strategy="fixed",
        )
        out.extend(fallback_chunks)

    return out


def chunk_documents_legal(
    docs: List[Dict], size: int = 500, overlap: int = 50, strategy: str = "legal"
) -> List[Dict]:
    """Drop-in replacement for :func:`chunk.chunk_documents`.

    When strategy="legal" (default), uses Pasal-aware chunking.
    Otherwise delegates to the original fixed/sentence strategies.
    """
    if strategy == "legal":
        return chunk_legal_documents(docs, size=size, overlap=overlap)
    return chunk_documents(docs, size=size, overlap=overlap, strategy=strategy)
