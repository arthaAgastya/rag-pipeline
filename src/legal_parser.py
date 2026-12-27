"""Parse Indonesian legal documents (UU, PP, PMK, PER, SE).

Extracts structured metadata and splits documents into Pasal-level units
with Ayat clauses and linked Penjelasan (elucidation).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Recurring page headers/footers to strip from Indonesian legal PDFs.
_HEADER_FOOTER_PATTERNS = [
    r"\bSALINAN\b",
    r"\bMENTERI KEUANGAN\b",
    r"\bREPUBLIK INDONESIA\b",
    r"\bHalaman\s+\d+\b",
    r"\bPage\s+\d+\b",
    r"\bLampiran\b\s*:\s*.*",
    r"^\s*\d+\s*$",
]


def clean_text(text: str) -> str:
    """Strip recurring headers, footers, page numbers from legal text."""
    lines = text.split("\n")
    cleaned: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(re.search(p, stripped, re.IGNORECASE) for p in _HEADER_FOOTER_PATTERNS):
            continue
        cleaned.append(stripped)
    return "\n".join(cleaned)


@dataclass
class LegalMetadata:
    jenis_aturan: Optional[str] = None   # UU, PP, PMK, PER, SE
    nomor: Optional[str] = None          # e.g. "168"
    tahun: Optional[int] = None          # e.g. 2023
    tentang: Optional[str] = None        # title/subject
    status: Optional[str] = None         # Berlaku, Diubah, Dicabut
    sumber: Optional[str] = None         # source file/URL
    pasal_count: int = 0


@dataclass
class Ayat:
    nomor: str
    teks: str


@dataclass
class Pasal:
    nomor: str
    teks: str
    ayat: List[Ayat] = field(default_factory=list)
    penjelasan: Optional[str] = None


@dataclass
class LegalDocument:
    metadata: LegalMetadata
    pasal: List[Pasal] = field(default_factory=list)
    penjelasan_umum: Optional[str] = None


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

_JENIS_RE = re.compile(
    r"\b(Undang-Undang|Peraturan Pemerintah|Peraturan Menteri Keuangan|"
    r"Peraturan Direktur Jenderal Pajak|Surat Edaran|Keputusan Menteri Keuangan)\b",
    re.IGNORECASE,
)


def _extract_jenis(text: str) -> Optional[str]:
    m = _JENIS_RE.search(text)
    if not m:
        return None
    word = m.group(1).lower()
    if "undang-undang" in word:
        return "UU"
    if "peraturan pemerintah" in word:
        return "PP"
    if "peraturan menteri keuangan" in word:
        return "PMK"
    if "peraturan direktur jenderal pajak" in word:
        return "PER"
    if "surat edaran" in word:
        return "SE"
    if "keputusan menteri keuangan" in word:
        return "KMK"
    return None


_NO_TAHUN_RE = re.compile(r"Nomor\s+(\d+)\s+Tahun\s+(\d{4})", re.IGNORECASE)


def _extract_nomor_tahun(text: str) -> tuple[Optional[str], Optional[int]]:
    m = _NO_TAHUN_RE.search(text)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


_STATUS_RE = re.compile(r"\b(Berlaku|Diubah|Dicabut)\b", re.IGNORECASE)


def extract_metadata(text: str, sumber: Optional[str] = None) -> LegalMetadata:
    jenis = _extract_jenis(text)
    nomor, tahun = _extract_nomor_tahun(text)
    status_m = _STATUS_RE.search(text)
    status = status_m.group(1).title() if status_m else None
    return LegalMetadata(
        jenis_aturan=jenis,
        nomor=nomor,
        tahun=tahun,
        tentang=None,
        status=status,
        sumber=sumber,
    )


# ---------------------------------------------------------------------------
# Structure parsing: Pasal / Ayat / Penjelasan
# ---------------------------------------------------------------------------

_PASAL_RE = re.compile(
    r"^Pasal\s+(\d+[A-Za-z]?(?:\([^)]*\))?)\b(.*)$", re.IGNORECASE | re.MULTILINE
)


def _split_pasal(text: str) -> List[tuple[str, str]]:
    """Split text into (pasal_number, pasal_text) pairs."""
    # Normalize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Find all Pasal markers
    matches = list(_PASAL_RE.finditer(text))
    if not matches:
        return [("", text.strip())]

    result: List[tuple[str, str]] = []
    for i, m in enumerate(matches):
        nomor = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        result.append((nomor, body))
    return result


_AYAT_RE = re.compile(r"^\(\s*(\d+)\s*\)\s*(.*)$", re.MULTILINE)


def _split_ayat(body: str) -> tuple[str, List[Ayat]]:
    """Separate the main Pasal text from its (1), (2), ... Ayat clauses.

    Uses the regex capture group (group 2) for each ayat's inline text, since
    slicing between consecutive match positions would only capture the newline
    separator between lines.
    """
    matches = list(_AYAT_RE.finditer(body))
    if not matches:
        return body.strip(), []

    main_text = body[: matches[0].start()].strip()
    ayat: List[Ayat] = []
    for i, m in enumerate(matches):
        nomor = m.group(1)
        teks = m.group(2).strip()
        # Append any continuation lines until the next ayat marker
        teks_start = m.end()
        teks_end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        continuation = body[teks_start:teks_end].strip()
        if continuation:
            teks = teks + " " + continuation
        ayat.append(Ayat(nomor=nomor, teks=teks))
    return main_text, ayat


_PENJELASAN_RE = re.compile(
    r"^Penjelasan\s+(?:atas\s+)?Pasal\s+(\d+[A-Za-z]?(?:\([^)]*\))?)\b(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def _extract_penjelasan(text: str) -> tuple[Optional[str], Dict[str, str]]:
    """Extract general Penjelasan and per-Pasal Penjelasan.

    Returns (penjelasan_umum, {pasal_nomor: penjelasan_teks}).
    Penjelasan text continues until the next structural marker (Pasal, Penjelasan Pasal, or end).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    penjelasan_umum: Optional[str] = None
    per_pasal: Dict[str, str] = {}

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _PENJELASAN_RE.match(line)
        if m:
            nomor = m.group(1)
            # Collect continuation lines until next structural marker
            collected: List[str] = [m.group(2).strip()] if m.group(2).strip() else []
            j = i + 1
            while j < len(lines):
                next_line = lines[j]
                # Stop at next Pasal, Penjelasan Pasal, or end
                if _PASAL_RE.match(next_line) or _PENJELASAN_RE.match(next_line):
                    break
                if next_line.strip():
                    collected.append(next_line.strip())
                j += 1
            per_pasal[nomor] = "\n".join(collected).strip()
            i = j
        else:
            # General Penjelasan (before any "Penjelasan Pasal X")
            if re.search(r"^Penjelasan\b", line, re.IGNORECASE) and not _PENJELASAN_RE.match(line):
                collected = [line]
                j = i + 1
                while j < len(lines):
                    next_line = lines[j]
                    if _PASAL_RE.match(next_line) or _PENJELASAN_RE.match(next_line):
                        break
                    if next_line.strip():
                        collected.append(next_line.strip())
                    j += 1
                umum_text = "\n".join(collected).strip()
                # Remove the "Penjelasan" header from the start
                umum_text = re.sub(r"^Penjelasan\s*", "", umum_text, flags=re.IGNORECASE).strip()
                if umum_text:
                    penjelasan_umum = umum_text
                i = j
            else:
                i += 1

    return penjelasan_umum, per_pasal


def parse_legal_document(text: str, sumber: Optional[str] = None) -> LegalDocument:
    """Parse a raw legal document text into a structured LegalDocument."""
    cleaned = clean_text(text)
    metadata = extract_metadata(cleaned, sumber=sumber)

    penjelasan_umum, per_pasal_penjelasan = _extract_penjelasan(cleaned)

    pasal_pairs = _split_pasal(cleaned)
    pasal_list: List[Pasal] = []
    for nomor, body in pasal_pairs:
        main_text, ayat = _split_ayat(body)
        pasal_list.append(
            Pasal(
                nomor=nomor,
                teks=main_text,
                ayat=ayat,
                penjelasan=per_pasal_penjelasan.get(nomor),
            )
        )

    metadata.pasal_count = len(pasal_list)
    return LegalDocument(
        metadata=metadata,
        pasal=pasal_list,
        penjelasan_umum=penjelasan_umum,
    )


# ---------------------------------------------------------------------------
# Flatten to RAG-ready chunks with metadata
# ---------------------------------------------------------------------------

def document_to_chunks(doc: LegalDocument) -> List[Dict]:
    """Flatten a LegalDocument into RAG chunks (one per Pasal).

    Each chunk contains the full Pasal text + linked Penjelasan, with rich
    metadata for pre-filtering.
    """
    m = doc.metadata
    chunks: List[Dict] = []

    for p in doc.pasal:
        parts = [f"Pasal {p.nomor}\n{p.teks}"]
        for a in p.ayat:
            parts.append(f"({a.nomor}) {a.teks}")
        if p.penjelasan:
            parts.append(f"Penjelasan Pasal {p.nomor}\n{p.penjelasan}")

        chunk_text = "\n".join(parts)

        citation = ""
        if m.jenis_aturan and m.nomor and m.tahun:
            citation = f"{m.jenis_aturan} Nomor {m.nomor} Tahun {m.tahun}"
        elif m.jenis_aturan and m.nomor:
            citation = f"{m.jenis_aturan} Nomor {m.nomor}"

        chunks.append(
            {
                "id": f"{m.jenis_aturan or 'UNK'}_{m.nomor or '0'}_pasal_{p.nomor}",
                "text": chunk_text,
                "metadata": {
                    "jenis_aturan": m.jenis_aturan or "",
                    "nomor": m.nomor or "",
                    "tahun": str(m.tahun or ""),
                    "tentang": m.tentang or "",
                    "status": m.status or "",
                    "pasal": p.nomor,
                    "citation": citation,
                    "sumber": m.sumber or "",
                },
            }
        )

    return chunks
