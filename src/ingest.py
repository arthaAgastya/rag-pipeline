"""Document ingestion: load text from files/URLs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List, Dict

SUPPORTED = {".txt", ".md", ".json", ".csv"}


def load_file(path: Path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported format: {ext}")
    text = path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".json":
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                text = "\n".join(str(o) for o in obj)
        except json.JSONDecodeError:
            pass
    return [{"id": _id(path, text), "source": str(path), "text": text}]


def load_directory(root: Path) -> List[Dict]:
    docs = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            docs.extend(load_file(p))
    return docs


def _id(path: Path, text: str) -> str:
    return hashlib.sha256((str(path) + text).encode()).hexdigest()[:16]
