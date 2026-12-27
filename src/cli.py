"""CLI: ingest documents and ask questions."""
import argparse
import sys
from pathlib import Path

from .pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(prog="rag", description="RAG pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a file or directory")
    p_ing.add_argument("source", type=Path)
    p_ing.add_argument("--chunk-size", type=int, default=500)
    p_ing.add_argument("--overlap", type=int, default=50)
    p_ing.add_argument("--strategy", type=str, default="fixed", choices=["fixed", "sentences"])
    p_ing.add_argument("--persist", type=str, default="./chroma_db")

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--model", type=str, default="qwen/qwen3.8-27b")
    p_ask.add_argument("--provider", type=str, default="groq", choices=["groq", "openai"])
    p_ask.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (e.g. http://localhost:11434/v1 for Ollama)")
    p_ask.add_argument("--persist", type=str, default="./chroma_db")

    args = parser.parse_args()
    persist = args.persist or None  # empty string => in-memory

    if args.cmd == "ingest":
        pipe = RAGPipeline(chunk_size=args.chunk_size, overlap=args.overlap,
                           store=__import__("src.store", fromlist=["VectorStore"]).VectorStore(persist_dir=persist))
        n = pipe.ingest(args.source, chunk_size=args.chunk_size, overlap=args.overlap, strategy=args.strategy)
        print(f"Ingested {n} chunks from {args.source}")

    elif args.cmd == "ask":
        pipe = RAGPipeline(store=__import__("src.store", fromlist=["VectorStore"]).VectorStore(persist_dir=persist),
                           generator=__import__("src.generate", fromlist=["Generator"]).Generator(model=args.model, provider=args.provider, base_url=args.base_url))
        res = pipe.ask(args.question, top_k=args.top_k)
        print(f"Q: {res['question']}\n")
        print(f"A: {res['answer']}\n")
        print("Sources:")
        for c in res["contexts"]:
            print(f"  - {c['source']} (dist={c['distance']:.3f})")


if __name__ == "__main__":
    main()
