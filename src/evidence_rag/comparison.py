"""Paired bootstrap comparisons on identical cases and corpus versions."""

import json
from pathlib import Path

import numpy as np


def compare_reports(left: Path, right: Path, seed: int = 42, samples: int = 5000) -> dict:
    a, b = [json.loads(path.read_text(encoding="utf-8")) for path in [left, right]]
    for field in ["corpus_sha256", "dataset_sha256"]:
        if a["manifest"][field] != b["manifest"][field]:
            raise ValueError("paired comparison requires the same corpus and dataset")
    baseline = {row["id"]: row for row in a["predictions"]}
    candidate = {row["id"]: row for row in b["predictions"]}
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("paired comparison requires the same nonempty set of case IDs")
    ids = sorted(baseline)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(samples, len(ids)))
    metrics = {}
    for name in ["em", "f1", "evidence_recall", "all_evidence_found"]:
        differences = np.array([candidate[i][name] - baseline[i][name] for i in ids])
        means = differences[draws].mean(axis=1)
        metrics[name] = {
            "candidate_minus_baseline": float(differences.mean()),
            "bootstrap_95_percent_interval": np.quantile(means, [0.025, 0.975]).tolist(),
        }
    return {
        "cases": len(ids),
        "seed": seed,
        "bootstrap_samples": samples,
        "metrics": metrics,
        "scope": "paired resampling of this slice only; intervals do not account for model "
        "sampling variation, dataset selection bias, or prompt tuning",
    }
