"""CLI: ingest documents and ask questions, with legal-aware options."""
import argparse
import sys
from pathlib import Path

from .pipeline import RAGPipeline
from .store import VectorStore
from .generate import Generator


def main():
    parser = argparse.ArgumentParser(prog="rag", description="RAG pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a file or directory")
    p_ing.add_argument("source", type=Path)
    p_ing.add_argument("--chunk-size", type=int, default=500)
    p_ing.add_argument("--overlap", type=int, default=50)
    p_ing.add_argument(
        "--strategy", type=str, default="legal",
        choices=["legal", "fixed", "sentences"],
        help="Chunking strategy: legal (Pasal-aware), fixed, or sentences",
    )
    p_ing.add_argument("--persist", type=str, default="./chroma_db")
    p_ing.add_argument(
        "--legal-mode", action="store_true",
        help="Use Pasal-aware legal chunking with rich metadata",
    )

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--model", type=str, default="qwen/qwen3.8-27b")
    p_ask.add_argument("--provider", type=str, default="groq", choices=["groq", "openai"])
    p_ask.add_argument("--base-url", type=str, default=None,
                       help="OpenAI-compatible base URL (e.g. http://localhost:11434/v1 for Ollama)")
    p_ask.add_argument("--persist", type=str, default="./chroma_db")
    p_ask.add_argument(
        "--legal-mode", action="store_true",
        help="Use strict legal citation prompting",
    )
    p_ask.add_argument(
        "--status-filter", type=str, default="Berlaku",
        choices=["Berlaku", "Diubah", "Dicabut", None],
        help="Only return chunks with this status (default: Berlaku)",
    )
    p_ask.add_argument(
        "--language", type=str, default="id", choices=["id", "en"],
        help="Response language (id=Indonesian, en=English)",
    )
    p_ask.add_argument(
        "--cite", action="store_true",
        help="Force strict citation format (implies --legal-mode)",
    )

    args = parser.parse_args()
    persist = args.persist or None

    store = VectorStore(persist_dir=persist)

    if args.cmd == "ingest":
        pipe = RAGPipeline(
            chunk_size=args.chunk_size, overlap=args.overlap,
            store=store, legal_mode=args.legal_mode,
        )
        n = pipe.ingest(
            args.source,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            strategy=args.strategy,
        )
        print(f"Ingested {n} chunks from {args.source}")

    elif args.cmd == "ask":
        legal_mode = args.legal_mode or args.cite
        status_filter = args.status_filter if args.status_filter != "None" else None
        pipe = RAGPipeline(
            store=store,
            generator=Generator(
                model=args.model, provider=args.provider, base_url=args.base_url,
                legal_mode=legal_mode, language=args.language,
            ),
            legal_mode=legal_mode,
            status_filter=status_filter,
            language=args.language,
        )
        res = pipe.ask(args.question, top_k=args.top_k)
        print(f"Q: {res['question']}\n")
        print(f"A: {res['answer']}\n")
        print("Sources:")
        for c in res["contexts"]:
            md = c.get("metadata", {})
            citation = md.get("citation", "")
            pasal = md.get("pasal", "")
            status = md.get("status", "")
            print(f"  - {c['source']} | {citation} | Pasal {pasal} | status={status} | dist={c['distance']:.3f}")


if __name__ == "__main__":
    main()
