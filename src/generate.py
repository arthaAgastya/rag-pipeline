"""Generation via an OpenAI-compatible LLM endpoint, with strict legal citation."""
from __future__ import annotations

import os
from typing import List, Dict, Optional

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Strict citation prompt for Indonesian legal/tax QA.
# Forces the model to cite exact regulation number, year, and Pasal.
CITATION_SYSTEM_PROMPT_ID = """Anda adalah asisten hukum perpajakan Indonesia. Jawab HANYA berdasarkan konteks yang diberikan.

Aturan ketat:
1. Setiap klaim harus diikuti dengan kutipan peraturan: [Jenis Aturan Nomor Tahun, Pasal X]
   Contoh: [UU Nomor 36 Tahun 2008, Pasal 21 ayat (1)]
2. Jika informasi tidak ada dalam konteks, katakan tepat: "Tidak ditemukan dalam peraturan yang tersedia."
3. Jangan menebak, jangan menyimpulkan di luar konteks, jangan mengarang pasal atau nomor peraturan.
4. Jika ada peraturan yang dicabut (status Dicabut), jangan gunakan sebagai dasar jawaban kecuali untuk membandingkan.
5. Jawab dalam bahasa Indonesia yang formal.

Format jawaban:
<jawab>Isi jawaban dengan kutipan peraturan</jawab>
<sumber>
- [UU Nomor 36 Tahun 2008, Pasal 21 ayat (1)] ...
</sumber>
"""

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant. Answer using ONLY the provided context.
If the answer isn't in the context, say you don't know.

Context:
{ctx}

Question: {question}
Answer:
"""


class Generator:
    def __init__(
        self,
        model: str = "qwen/qwen3.8-27b",
        provider: str = "groq",
        base_url: str | None = None,
        api_key: str | None = None,
        legal_mode: bool = False,
        language: str = "id",
    ):
        self.model = model
        self.provider = provider
        if provider == "groq":
            self.base_url = base_url or os.environ.get("GROQ_BASE_URL", GROQ_BASE_URL)
            self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        else:
            self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        self.legal_mode = legal_mode
        self.language = language  # "id" or "en"

    def _build_prompt(self, question: str, contexts: List[Dict]) -> str:
        if self.legal_mode:
            ctx_parts: List[str] = []
            for i, c in enumerate(contexts):
                md = c.get("metadata", {})
                citation = md.get("citation", "")
                pasal = md.get("pasal", "")
                jenis = md.get("jenis_aturan", "")
                nomor = md.get("nomor", "")
                tahun = md.get("tahun", "")
                status = md.get("status", "")
                src = c.get("source", "")
                ctx_parts.append(
                    f"[{i+1}] {c['text']}\n"
                    f"    Metadata: jenis_aturan={jenis}, nomor={nomor}, tahun={tahun}, "
                    f"pasal={pasal}, status={status}, sumber={src}, citation={citation}"
                )
            ctx = "\n\n".join(ctx_parts)

            if self.language == "id":
                return (
                    f"{CITATION_SYSTEM_PROMPT_ID}\n\n"
                    f"Konteks:\n{ctx}\n\n"
                    f"Pertanyaan: {question}\nJawab:"
                )
            return (
                f"You are an Indonesian tax law assistant. Answer using ONLY the provided context.\n"
                f"Cite every claim as [Regulation Number Year, Article X].\n"
                f"If not found, say exactly: 'Not found in available regulations.'\n\n"
                f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
            )

        # Default (non-legal) prompt
        ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(contexts))
        return DEFAULT_SYSTEM_PROMPT.format(ctx=ctx, question=question)

    def generate(self, question: str, contexts: List[Dict]) -> str:
        prompt = self._build_prompt(question, contexts)
        try:
            from openai import OpenAI
            client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            r = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return r.choices[0].message.content.strip()
        except ImportError:
            # Fallback: print prompt (no LLM client available)
            return f"[no openai SDK] Prompt:\n{prompt}"
