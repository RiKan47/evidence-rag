import json
from pathlib import Path

import pytest

from evidence_rag.corpus import ingest
from evidence_rag.engine import Engine
from evidence_rag.evaluation import answer_scores, evaluate, read_questions
from evidence_rag.retrieval import Retriever


def test_em_and_f1_normalization_and_repeated_tokens():
    assert answer_scores("The SQLite!", ["SQLite"]) == (1, 1)
    assert answer_scores("cache cache", ["cache"]) == (0, pytest.approx(2 / 3))
    assert answer_scores("wrong", ["correct", "wrong"]) == (1, 1)


def test_evidence_labels_must_exist(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps({"id": "q", "question": "why", "answers": ["yes"], "evidence_ids": ["missing"]})
    )
    with pytest.raises(ValueError, match="missing"):
        read_questions(path, {"present"})


def test_report_escapes_model_output_and_records_provenance(tmp_path):
    engine = Engine(Retriever(ingest(Path("examples/corpus.jsonl"))))
    summary = evaluate(engine, Path("examples/questions.jsonl"), tmp_path)
    payload = json.loads((tmp_path / "report.json").read_text())
    assert summary["cases"] == 10
    assert payload["manifest"]["corpus_sha256"]
    assert payload["manifest"]["dataset_sha256"]
    assert len(payload["predictions"]) == 10
    assert summary["all_evidence_found"] == 1
    assert summary["em"] == 0  # Passages are not short-form generated answers.


def test_invalid_dataset_cannot_produce_success_report(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    engine = Engine(Retriever(ingest(Path("examples/corpus.jsonl"))))
    with pytest.raises(ValueError, match="empty"):
        evaluate(engine, path, tmp_path / "report")
    assert not (tmp_path / "report" / "report.json").exists()
