"""Question answering with an explicit boundary between passages and generation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .retrieval import Retriever


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    retrieval_method: str
    evidence: list[dict]
    timing_ms: dict[str, float]
    context_truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Engine:
    def __init__(
        self, retriever: Retriever, mode: str = "passages", retrieval_enabled: bool = True
    ):
        if mode not in {"passages", "flashrag"}:
            raise ValueError("mode must be passages or flashrag")
        self.retriever, self.mode = retriever, mode
        self.retrieval_enabled = retrieval_enabled
        self.backend = None
        if mode == "flashrag":
            from .research import FlashBackend

            self.backend = FlashBackend()

    def ask(self, question: str, top_k: int = 3, expand: int = 0) -> Answer:
        start = time.perf_counter()
        if not question.strip() or len(question) > 2000:
            raise ValueError("question must contain 1–2,000 characters")
        hits = self.retriever.search(question, top_k, expand) if self.retrieval_enabled else []
        retrieved = time.perf_counter()
        truncated = False
        if not hits and (self.retrieval_enabled or self.backend is None):
            answer = "No matching passages found."
        elif self.backend is None:
            answer = hits[0].chunk.text
        else:
            answer, truncated = self.backend.answer(question, hits)
        done = time.perf_counter()
        return Answer(
            question,
            answer,
            self.mode,
            self.retriever.method,
            [h.to_dict() for h in hits],
            {
                "retrieval": (retrieved - start) * 1000,
                "generation": (done - retrieved) * 1000,
                "total": (done - start) * 1000,
            },
            truncated,
        )
