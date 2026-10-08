import json

import pytest

from evidence_rag.comparison import compare_reports


def report(path, scores, corpus="same"):
    payload = {
        "manifest": {"corpus_sha256": corpus, "dataset_sha256": "dataset"},
        "predictions": [
            {"id": str(i), "em": s, "f1": s, "evidence_recall": s, "all_evidence_found": s}
            for i, s in enumerate(scores)
        ],
    }
    path.write_text(json.dumps(payload))


def test_paired_comparison_is_reproducible_and_directional(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    report(a, [0, 0, 1, 1])
    report(b, [1, 1, 1, 1])
    result = compare_reports(a, b)
    assert result == compare_reports(a, b)
    assert result["metrics"]["em"]["candidate_minus_baseline"] == 0.5
    low, high = result["metrics"]["em"]["bootstrap_95_percent_interval"]
    assert 0 <= low <= 0.5 <= high <= 1


def test_different_corpora_cannot_be_compared_as_paired(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    report(a, [1])
    report(b, [1], corpus="changed")
    with pytest.raises(ValueError, match="same corpus"):
        compare_reports(a, b)
