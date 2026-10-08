"""Per-case QA and retrieval scoring, with reproducibility metadata and HTML output."""

from __future__ import annotations

import datetime
import hashlib
import html
import importlib.metadata
import json
import os
import platform
import re
import statistics
import string
import subprocess
from collections import Counter
from pathlib import Path

from .corpus import digest
from .engine import Engine


def normalize(answer: str) -> list[str]:
    answer = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", answer).split()


def answer_scores(prediction: str, answers: list[str]) -> tuple[float, float]:
    predicted = normalize(prediction)
    exact, best = 0.0, 0.0
    for answer in answers:
        gold = normalize(answer)
        exact = max(exact, float(predicted == gold))
        common = sum((Counter(predicted) & Counter(gold)).values())
        f1 = (
            2 * common / (len(predicted) + len(gold))
            if common
            else float(not gold and not predicted)
        )
        best = max(best, f1)
    return exact, best


def read_questions(path: Path, document_ids: set[str]) -> list[dict]:
    items, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item.get("id"), str) or not item["id"] or item["id"] in seen:
            raise ValueError("evaluation ids must be nonempty unique strings")
        seen.add(item["id"])
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError("each evaluation case needs a question")
        for field in ["answers", "evidence_ids"]:
            value = item.get(field)
            if (
                not isinstance(value, list)
                or not value
                or any(not isinstance(s, str) or not s.strip() for s in value)
            ):
                raise ValueError(f"each evaluation case needs a nonempty {field} list")
        if not set(item["evidence_ids"]) <= document_ids:
            raise ValueError("evaluation references documents missing from the corpus")
        items.append(item)
    if not items:
        raise ValueError("evaluation dataset is empty")
    return items


def percentile(values: list[float], fraction: float) -> float:
    # Nearest-rank percentile; useful for diagnostics, not a ten-case capacity claim.
    import math

    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def evaluate(engine: Engine, dataset: Path, output: Path, top_k: int = 3, expand: int = 0) -> dict:
    cases = read_questions(dataset, {c.document_id for c in engine.retriever.chunks})
    rows = []
    for case in cases:
        result = engine.ask(case["question"], top_k, expand).to_dict()
        gold = set(case["evidence_ids"])
        found = {e["document_id"] for e in result["evidence"]}
        # MRR is the first relevant SEARCH chunk; expansion is excluded from this rank metric.
        ranked = [e for e in result["evidence"] if e["origin"] == "search"]
        rank = next((i for i, e in enumerate(ranked, 1) if e["document_id"] in gold), None)
        em, f1 = answer_scores(result["answer"], case["answers"])
        rows.append(
            {
                **result,
                "id": case["id"],
                "gold_answers": case["answers"],
                "gold_evidence_ids": sorted(gold),
                "em": em,
                "f1": f1,
                "evidence_recall": len(found & gold) / len(gold),
                "all_evidence_found": float(gold <= found),
                "mrr": 1 / rank if rank else 0.0,
                "cited_evidence_recall": len({c["document_id"] for c in result["citations"]} & gold)
                / len(gold),
            }
        )
    summary = {
        name: statistics.mean(row[name] for row in rows)
        for name in [
            "em",
            "f1",
            "evidence_recall",
            "all_evidence_found",
            "mrr",
            "cited_evidence_recall",
        ]
    }
    summary.update(
        {
            "cases": len(rows),
            "latency_median_ms": statistics.median(r["timing_ms"]["total"] for r in rows),
            "latency_p95_ms": percentile([r["timing_ms"]["total"] for r in rows], 0.95),
        }
    )
    if engine.mode in {"agent", "qwen"}:
        accepted = [r for r in rows if r["status"] == "answered"]
        summary.update(
            answered_rate=len(accepted) / len(rows),
            answered_em=statistics.mean(r["em"] for r in accepted) if accepted else None,
            mean_model_calls=statistics.mean(r["usage"]["model_calls"] for r in rows),
            mean_tool_calls=statistics.mean(r["usage"]["tool_calls"] for r in rows),
            mean_input_tokens=statistics.mean(r["usage"]["input_tokens"] for r in rows),
            mean_output_tokens=statistics.mean(r["usage"]["output_tokens"] for r in rows),
        )
    versions = {}
    for package in [
        "evidence-rag",
        "flashrag-dev",
        "torch",
        "transformers",
        "sentence-transformers",
        "numpy",
    ]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        repository = Path(__file__).resolve().parents[2]
        if not (repository / ".git").exists():
            raise OSError("source checkout unavailable")
        commit = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repository), "status", "--porcelain"], text=True
            )
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    manifest = {
        "corpus_sha256": digest(engine.retriever.chunks),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "logical_cpus": os.cpu_count(),
        "retrieval_enabled": engine.retrieval_enabled,
        "platform": platform.platform(),
        "versions": versions,
        "method": engine.retriever.method,
        "mode": engine.mode,
        "top_k": top_k,
        "expand": expand,
        "dense_model": engine.retriever.model_name if engine.retriever.method != "bm25" else None,
        "dense_revision": engine.retriever.revision,
        "timing_scope": "per-question retrieval + answering; engine initialization excluded; "
        "first dense query includes encoder initialization and corpus encoding",
    }
    if engine.mode in {"agent", "qwen"}:
        from .agent import AGENT_MODEL, AGENT_REVISION

        manifest.update(
            generator_model=AGENT_MODEL,
            generator_revision=AGENT_REVISION,
            max_steps=engine.agent.max_steps,
            deadline_seconds=engine.agent.timeout,
            quote_check="exact quotation in a read observation; not semantic entailment",
        )
    if engine.mode == "flashrag":
        from .research import GENERATOR_MODEL, GENERATOR_REVISION

        manifest.update(generator_model=GENERATOR_MODEL, generator_revision=GENERATOR_REVISION)
    output.mkdir(parents=True, exist_ok=True)
    payload = {"manifest": manifest, "summary": summary, "predictions": rows}
    (output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    table = []
    for row in rows:
        evidence = ", ".join(e["document_id"] for e in row["evidence"])
        table.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(value))}</td>"
                for value in [
                    row["id"],
                    row["question"],
                    row["answer"],
                    row["em"],
                    round(row["f1"], 3),
                    row["evidence_recall"],
                    evidence,
                ]
            )
            + "</tr>"
        )
    page = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>Evidence RAG evaluation</title><style>body{font:16px system-ui;"
        "margin:2rem}table{border-collapse:collapse}td,th{border:1px solid #ccc;"
        "padding:.6rem;vertical-align:top}pre{white-space:pre-wrap}</style>"
        "<h1>Evaluation report</h1><p>Retrieved sources do not prove answer support. "
        "EM/F1 are answer-overlap metrics, not hallucination measurements.</p><pre>"
        + html.escape(json.dumps({"manifest": manifest, "summary": summary}, indent=2))
        + "</pre><table><tr><th>ID</th><th>Question</th><th>Answer</th><th>EM</th>"
        "<th>F1</th><th>Evidence recall</th><th>Retrieved documents</th></tr>"
        + "".join(table)
        + "</table></html>"
    )
    (output / "report.html").write_text(page, encoding="utf-8")
    return summary
