"""Run matched configurations and keep all per-case results."""

import argparse
import json
import time
from pathlib import Path

from evidence_rag.corpus import load_index
from evidence_rag.engine import Engine
from evidence_rag.evaluation import evaluate
from evidence_rag.retrieval import Retriever

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=Path, default=Path("work/index.json"))
parser.add_argument("--dataset", type=Path, default=Path("examples/questions.jsonl"))
parser.add_argument("--output", type=Path, default=Path("results/comparison"))
parser.add_argument("--research", action="store_true")
args = parser.parse_args()
chunks = load_index(args.index)
configurations = [("bm25-passages", "bm25", "passages", True)]
if args.research:
    configurations += [
        ("no-retrieval", "bm25", "flashrag", False),
        ("bm25-flashrag", "bm25", "flashrag", True),
        ("dense-flashrag", "dense", "flashrag", True),
        ("hybrid-flashrag", "hybrid", "flashrag", True),
    ]
comparison = []
for name, method, mode, enabled in configurations:
    started = time.perf_counter()
    engine = Engine(Retriever(chunks, method), mode, retrieval_enabled=enabled)
    startup_ms = (time.perf_counter() - started) * 1000
    summary = evaluate(engine, args.dataset, args.output / name)
    comparison.append({"configuration": name, "engine_startup_ms": startup_ms, **summary})
    del engine
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
print(json.dumps(comparison, indent=2))
