"""Exercise the real FlashRAG pipeline without downloading model weights in CI."""

from pathlib import Path

import pytest

pytest.importorskip("flashrag")

from evidence_rag import research  # noqa: E402
from evidence_rag.corpus import ingest  # noqa: E402
from evidence_rag.retrieval import Retriever  # noqa: E402


class StubTokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, tokens, **kwargs):
        return " ".join(tokens)


class StubGenerator:
    tokenizer = StubTokenizer()

    def generate(self, prompts):
        assert "SQLite" in prompts[0]
        assert "Question:" in prompts[0]
        return ["SQLite"]


def test_real_flashrag_pipeline_accepts_injected_components(monkeypatch):
    monkeypatch.setattr(research, "LocalGenerator", StubGenerator)
    backend = research.FlashBackend()
    hits = Retriever(ingest(Path("examples/corpus.jsonl"))).search("Atlas database")
    assert backend.answer("Which database does Atlas use?", hits) == ("SQLite", False)


def test_prompt_budget_is_reported():
    prompt = research.BudgetPrompt(StubTokenizer())
    result = prompt.get_string(question="why?", retrieval_result=[{"contents": "x " * 1000}])
    assert prompt.truncated
    assert len(result.split()) == 510
