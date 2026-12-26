"""Minimal end-to-end RAG example."""
from src.pipeline import RAGPipeline

pipe = RAGPipeline()

# 1. Ingest a folder of .txt/.md files
n = pipe.ingest("./data")
print(f"Ingested {n} chunks")

# 2. Ask
res = pipe.ask("What is the refund policy?")
print(res["answer"])
print("\nSources:")
for c in res["contexts"]:
    print(f"  - {c['source']} (dist={c['distance']:.3f})")
