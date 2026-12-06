"""Question answering with an explicit boundary between passages and generation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .retrieval import Retriever, tokens


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    retrieval_method: str
    evidence: list[dict]
    timing_ms: dict[str, float]
    context_truncated: bool = False
    status: str = "unverified"
    citations: list[dict] = field(default_factory=list)
    trace_id: str | None = None
    trace: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Engine:
    def __init__(
        self,
        retriever: Retriever,
        mode: str = "passages",
        retrieval_enabled: bool = True,
        trace_db: Path = Path("work/traces.sqlite3"),
        max_steps: int = 4,
        min_confidence: float = 0.0,
    ):
        if mode not in {"passages", "flashrag", "qwen", "agent"}:
            raise ValueError("mode must be passages, flashrag, qwen, or agent")
        self.retriever, self.mode = retriever, mode
        self.retrieval_enabled = retrieval_enabled
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        # Share of the question's idf mass the best passage must cover before it
        # is treated as evidence. 0 disables the gate.
        self.min_confidence = min_confidence
        self.backend = None
        self.agent = None
        if mode in {"qwen", "agent"}:
            from .agent import AgentRunner
            from .traces import TraceStore

            self.agent = AgentRunner(
                retriever, TraceStore(trace_db), max_steps=max_steps, single_shot=mode == "qwen"
            )
        if mode == "flashrag":
            from .research import FlashBackend

            self.backend = FlashBackend()

    def ask(self, question: str, top_k: int = 3, expand: int = 0) -> Answer:
        if self.agent is not None:
            if expand:
                raise ValueError("agent/qwen modes use read tools rather than neighbor expansion")
            result = self.agent.run(question, top_k)
            return Answer(retrieval_method=self.retriever.method, mode=self.mode, **result)
        start = time.perf_counter()
        if not question.strip() or len(question) > 2000:
            raise ValueError("question must contain 1–2,000 characters")
        hits = self.retriever.search(question, top_k, expand) if self.retrieval_enabled else []
        if hits and self.min_confidence:
            mass = sum(self.retriever.idf.get(token, 0.0) for token in set(tokens(question)))
            covered = hits[0].score / (2.5 * mass) if mass else 0.0
            if covered < self.min_confidence:
                hits = []
        retrieved = time.perf_counter()
        truncated = False
        if not hits and (self.retrieval_enabled or self.backend is None):
            answer = (
                "No confident match in the indexed documents. Try a more specific question."
                if self.min_confidence
                else "No matching passages found."
            )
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
