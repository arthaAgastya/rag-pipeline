---
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
tags:
  - rag
  - retrieval-augmented-generation
  - embeddings
  - chromadb
  - llm
  - fastapi
  - streamlit
sdk: streamlit
sdk_version: 1.30.0
app_file: app.py
---

<h1 align="center">🔍 RAG Pipeline — Retrieval-Augmented Generation</h1>

<p align="center">
  A clean, modular, production-ready <strong>RAG</strong> pipeline: ingest → chunk → embed → store → retrieve → generate. Built for real client demos and Indonesian/English knowledge bases.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="ChromaDB" src="https://img.shields.io/badge/ChromaDB-4A154B">
  <img alt="Sentence-Transformers" src="https://img.shields.io/badge/Sentence--Transformers-FF6F00">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="OpenAI-compatible" src="https://img.shields.io/badge/OpenAI--compatible-412991?logo=openai&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue">
</p>

---

## 🚀 How to use this Space

1. **Cold-start**: Visit the Space URL — it may take a minute to wake on first load.
2. **Set your provider** (sidebar):
   - **Ollama (local)**: Provider = `openai`, Model = `qwen3.5:9b`, Base URL = `http://localhost:11434/v1`
   - **Groq**: Provider = `groq`, Model = `qwen/qwen3.8-27b`, set `GROQ_API_KEY` in Space Settings → Secrets
3. **Upload Indonesian tax/finance laws** (`.txt` files) to the data folder, or convert PDFs first:
   ```bash
   python -m src.pdf_to_txt ./downloads/*.pdf --out-dir ./data/indonesian-law/tax --overwrite
   ```
4. **Click "Ingest documents"** to build the vector store.
5. **Ask questions**, e.g.:
   - *"Berapa tarif PPh Pasal 21 untuk Rp100 juta?"*
   - *"Apa saja objek pajak PPh Pasal 23?"*

Enable **Legal mode** and **Status filter: Berlaku** for Pasal-aware citations and to exclude revoked regulations.

---

## ✨ Why this repo

- **Modular** — every stage (`ingest`, `chunk`, `embed`, `store`, `retrieve`, `generate`) is standalone. Swap embeddings, vector stores, or LLMs without touching the rest.
- **Pluggable** — bring your own embedder (`fn=`), store (Chroma or in-memory cosine fallback), or generator (OpenAI-compatible: Groq, Ollama, vLLM).
- **Two chunking strategies** — `fixed` (character windows) or `sentences` (keeps sentences intact).
- **Edge-friendly** — works offline with local embeddings and a local LLM endpoint.
- **Serve it** — FastAPI API + Streamlit demo UI included.

## 🏗 Architecture

```
Documents ──► Ingest ──► Chunk ──► Embed ──► Store (Chroma)
                                                 │
Question ──► Embed ──► Retrieve (top-k) ─────────┘
                               │
                               ▼
                        Generate (LLM with context)
```

## 📂 Project structure

```
rag-pipeline/
├── src/
│   ├── __init__.py
│   ├── ingest.py      # load files/directories (.txt, .md, .json, .csv)
│   ├── chunk.py       # fixed-size or sentence-aware chunking with overlap
│   ├── embed.py       # sentence-transformers (or custom fn)
│   ├── store.py       # ChromaDB + in-memory cosine fallback
│   ├── retrieve.py    # top-k retrieval
│   ├── generate.py    # OpenAI-compatible generation (Groq default)
│   ├── pipeline.py    # end-to-end orchestrator
│   ├── cli.py         # command-line interface (ingest / ask)
│   ├── api.py         # FastAPI serving layer
│   └── pdf_to_txt.py  # PDF → plain-text converter
├── app.py             # Streamlit demo UI
├── examples/basic.py
├── tests/
│   ├── test_chunk.py
│   ├── test_store.py
│   ├── test_retrieve.py
│   ├── test_pipeline.py
│   └── test_pdf_to_txt.py
├── requirements.txt
└── LICENSE
```

## 🚀 Quick start

```bash
git clone https://github.com/arthaAgastya/rag-pipeline.git
cd rag-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 0. Set your Groq API key (default provider)
export GROQ_API_KEY=gsk_...

# 1. Put your .txt / .md files in ./data
mkdir -p data && echo "Our refund policy is 30 days." > data/policy.txt

# 2. Ingest
python -m src.cli ingest ./data  # persists to ./chroma_db by default

# 3. Ask (same store, works in a separate process)
python -m src.cli ask "What is the refund policy?" --top-k 5  # uses Groq (qwen/qwen3.8-27b) by default
```

## 📄 Convert PDF laws to text (for Indonesian tax/finance laws)

Government regulations usually come as PDFs. Convert them to text before ingesting:

```bash
# Install PDF dependencies
pip install pypdf pdfplumber

# Convert single PDF
python -m src.pdf_to_txt ./downloads/UU_PPh.pdf --out-dir ./data/indonesian-law/tax

# Convert all PDFs in a folder
python -m src.pdf_to_txt ./downloads/*.pdf --out-dir ./data/indonesian-law/tax --overwrite

# Then ingest
python -m src.cli ingest ./data/indonesian-law --strategy sentences --chunk-size 800 --overlap 100

# Ask
python -m src.cli ask "Apa saja objek pajak PPh Pasal 21?" \
  --provider openai --model qwen3.5:9b --base-url http://localhost:11434/v1 --top-k 5
```

### CLI options

```bash
# Ingest with sentence-aware chunking
python -m src.cli ingest ./data --strategy sentences --chunk-size 500 --overlap 50

# Ask with a different model/provider
python -m src.cli ask "..." --model qwen/qwen3.8-27b --provider groq --top-k 5
```

## 🖥 Serve & demo

**FastAPI server:**

```bash
uvicorn src.api:app --reload --port 8000
# POST /ingest   {"source": "./data", "chunk_size": 500, "overlap": 50, "strategy": "fixed"}
# POST /ask      {"question": "...", "top_k": 5}
# GET  /health
```

**Streamlit UI:**

```bash
streamlit run app.py
```

**Persistence:** the CLI defaults `--persist ./chroma_db`, so `ingest` and `ask` share the same ChromaDB store across separate processes. Requires `chromadb` (in `requirements.txt`). Pass `--persist ""` for in-memory (data lost between calls).

## ⚙️ Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key (default provider) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq endpoint |
| `OPENAI_API_KEY` | — | OpenAI API key (when `--provider openai`) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint (use Ollama/vLLM here) |

## 🐍 Python API

```python
from src.pipeline import RAGPipeline

pipe = RAGPipeline()  # defaults: Groq qwen/qwen3.8-27b + sentence-transformers + Chroma
pipe.ingest("./data")
res = pipe.ask("What is the refund policy?", top_k=5)
print(res["answer"])
for c in res["contexts"]:
    print(c["source"], c["distance"])

# Use a different provider/model:
# pipe = RAGPipeline(generator=Generator(model="gpt-4o-mini", provider="openai"))
```

## 🧪 Tests

```bash
pytest -q
```

## 🤝 Commercial inquiries

For custom RAG pipelines, evaluation rubrics, or production NLP deployments, see [Sleepy Neuron Laboratory](https://github.com/SleepyNeuron).

---

<p align="center">
  <sub>Built with 🇮🇩 by <a href="https://github.com/arthaAgastya">I Made Artha Agastya, Ph.D.</a> · Apache-2.0</sub>
</p>
