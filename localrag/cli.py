from __future__ import annotations

import argparse
import json

from .rag import LocalRAG
from .server import run_stdio


def main() -> None:
    parser = argparse.ArgumentParser(prog="localrag")
    parser.add_argument("--root", default=None, help="Workspace root. Defaults to current directory.")
    parser.add_argument("--index", default=None, help="Index JSON path. Defaults to .localrag/index.json.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index files or directories.")
    ingest.add_argument("paths", nargs="+")
    ingest.add_argument("--chunk-size", type=int, default=900)
    ingest.add_argument("--overlap", type=int, default=120)

    search = subparsers.add_parser("search", help="Search indexed documents.")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)

    answer = subparsers.add_parser("answer", help="Retrieve source context for a question.")
    answer.add_argument("question")
    answer.add_argument("--top-k", type=int, default=5)

    subparsers.add_parser("stats", help="Show index stats.")
    subparsers.add_parser("serve", help="Run MCP stdio server.")

    args = parser.parse_args()
    if args.command == "serve":
        run_stdio()
        return

    rag = LocalRAG(root=args.root, index_path=args.index)
    if args.command == "ingest":
        output = rag.ingest(args.paths, chunk_size=args.chunk_size, overlap=args.overlap)
    elif args.command == "search":
        output = rag.search(args.query, top_k=args.top_k)
    elif args.command == "answer":
        output = rag.answer(args.question, top_k=args.top_k)
    else:
        output = rag.stats()

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
