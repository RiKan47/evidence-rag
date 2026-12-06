"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import ingest, load_index, save_index
from .engine import Engine
from .retrieval import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Traceable document QA and evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="ingest text, Markdown, JSONL, and text PDFs")
    index.add_argument("corpus", type=Path)
    index.add_argument("--output", type=Path, default=Path("work/index.json"))
    index.add_argument("--chunk-size", type=int, default=120)
    index.add_argument("--overlap", type=int, default=20)
    replay = sub.add_parser("replay", help="verify a saved run without model calls")
    replay.add_argument("run_id")
    replay.add_argument("--index", type=Path, default=Path("work/index.json"))
    replay.add_argument("--trace-db", type=Path, default=Path("work/traces.sqlite3"))
    replay.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    for command in ["ask", "evaluate", "serve"]:
        child = sub.add_parser(command)
        child.add_argument("--index", type=Path, default=Path("work/index.json"))
        child.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
        child.add_argument(
            "--mode", choices=["passages", "flashrag", "qwen", "agent"], default="passages"
        )
        child.add_argument("--top-k", type=int, default=3)
        child.add_argument("--expand", type=int, default=0)
        child.add_argument("--trace-db", type=Path, default=Path("work/traces.sqlite3"))
        child.add_argument("--max-steps", type=int, default=4)
        if command == "ask":
            child.add_argument("question")
        elif command == "evaluate":
            child.add_argument("dataset", type=Path)
            child.add_argument(
                "--no-retrieval",
                action="store_true",
                help="run a local-model baseline without document context",
            )
            child.add_argument("--output", type=Path, default=Path("results/run"))
        else:
            child.add_argument("--host", default="127.0.0.1")
            child.add_argument("--port", type=int, default=8000)
            child.add_argument(
                "--public-demo", action="store_true", help="serve only the read-only passage demo"
            )
    args = parser.parse_args()
    try:
        if args.command == "index":
            chunks = ingest(args.corpus, args.chunk_size, args.overlap)
            save_index(args.output, chunks)
            print(json.dumps({"chunks": len(chunks), "index": str(args.output)}))
            return
        retriever = Retriever(load_index(args.index), args.method)
        if getattr(args, "no_retrieval", False) and args.mode != "flashrag":
            raise ValueError("--no-retrieval requires --mode flashrag")
        if args.command == "replay":
            from .agent import replay
            from .traces import TraceStore

            print(json.dumps(replay(TraceStore(args.trace_db), args.run_id, retriever), indent=2))
            return
        if getattr(args, "public_demo", False) and (args.mode, args.method) != ("passages", "bm25"):
            raise ValueError("public demo requires BM25 passage retrieval")
        engine = Engine(
            retriever,
            args.mode,
            retrieval_enabled=not getattr(args, "no_retrieval", False),
            trace_db=args.trace_db,
            max_steps=args.max_steps,
        )
        if args.command == "ask":
            print(
                json.dumps(engine.ask(args.question, args.top_k, args.expand).to_dict(), indent=2)
            )
        elif args.command == "evaluate":
            from .evaluation import evaluate

            print(
                json.dumps(
                    evaluate(engine, args.dataset, args.output, args.top_k, args.expand), indent=2
                )
            )
        else:
            import uvicorn

            from .api import create_app

            uvicorn.run(
                create_app(engine, public_demo=args.public_demo),
                host=args.host,
                port=args.port,
                access_log=not args.public_demo,
                limit_concurrency=32 if args.public_demo else None,
            )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"error: {error}\n")
