"""Generation via an OpenAI-compatible LLM endpoint."""
from __future__ import annotations

import os
from typing import List, Dict


GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class Generator:
    def __init__(self, model: str = "llama-3.3-70b-versatile", provider: str = "groq",
                 base_url: str | None = None, api_key: str | None = None):
        self.model = model
        self.provider = provider
        if provider == "groq":
            self.base_url = base_url or os.environ.get("GROQ_BASE_URL", GROQ_BASE_URL)
            self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        else:
            self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def generate(self, question: str, contexts: List[Dict]) -> str:
        ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(contexts))
        prompt = (
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "If the answer isn't in the context, say you don't know.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
        )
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
