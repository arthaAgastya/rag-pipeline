"""Streamlit demo UI for the RAG pipeline.

Run with:

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.pipeline import RAGPipeline
from src.store import VectorStore
from src.generate import Generator
from src.embed import Embedder

st.set_page_config(page_title="RAG Pipeline — Demo", page_icon="🔍", layout="wide")

st.title("🔍 RAG Pipeline — Demo")
st.caption("Ingest documents, then ask questions. Powered by Groq (Qwen) + sentence-transformers + ChromaDB.")

with st.sidebar:
    st.header("⚙️ Settings")
    model = st.text_input("LLM model (Groq)", value="qwen/qwen3.8-27b")
    provider = st.selectbox("Provider", ["groq", "openai"], index=0)
    top_k = st.slider("Top-K retrieval", min_value=1, max_value=10, value=5)
    chunk_size = st.number_input("Chunk size (chars)", min_value=100, max_value=2000, value=500, step=50)
    overlap = st.number_input("Chunk overlap (chars)", min_value=0, max_value=500, value=50, step=10)
    strategy = st.selectbox("Chunking strategy", ["fixed", "sentences"], index=0)
    st.divider()
    st.subheader("Data source")
    source = st.text_input("Folder or file of .txt/.md docs", value="./data")
    if st.button("Ingest documents", type="primary"):
        with st.spinner("Ingesting..."):
            try:
                pipe = RAGPipeline(
                    embedder=Embedder(),
                    store=VectorStore(),
                    generator=Generator(model=model, provider=provider),
                )
                n = pipe.ingest(source, chunk_size=int(chunk_size), overlap=int(overlap), strategy=strategy)
                st.session_state["pipe"] = pipe
                st.success(f"Ingested {n} chunks from `{source}`")
            except Exception as exc:
                st.error(f"Ingest failed: {exc}")

st.subheader("❓ Ask a question")
question = st.text_input("Your question", placeholder="e.g. What is the refund policy?")
ask_btn = st.button("Ask", type="primary")

if ask_btn and question:
    if "pipe" not in st.session_state:
        st.warning("Please ingest documents first.")
    else:
        pipe: RAGPipeline = st.session_state["pipe"]
        with st.spinner("Retrieving & generating..."):
            try:
                res = pipe.ask(question, top_k=top_k)
            except Exception as exc:
                st.error(f"Ask failed: {exc}")
                st.stop()
        st.markdown("### Answer")
        st.write(res["answer"])
        st.divider()
        st.markdown("### Sources")
        for i, c in enumerate(res["contexts"], 1):
            st.markdown(f"**[{i}]** `{c['source']}` (distance `{c['distance']:.3f}`)")
            st.caption(c["text"][:300] + ("…" if len(c["text"]) > 300 else ""))
