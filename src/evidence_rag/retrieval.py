"""BM25, cosine retrieval, reciprocal-rank fusion, and bounded context expansion."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass

from .corpus import Chunk

# Function words and discourse fillers. Excluding these stops a vague question
# ("what else?") from matching an arbitrary passage on a token with no content.
STOPWORDS = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "any",
    "anything",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "else",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "here",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "know",
    "me",
    "more",
    "most",
    "my",
    "not",
    "of",
    "on",
    "or",
    "our",
    "please",
    "she",
    "should",
    "so",
    "some",
    "something",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    origin: str = "search"

    def to_dict(self) -> dict:
        return {**asdict(self.chunk), "score": self.score, "origin": self.origin}


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        method: str = "bm25",
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        revision: str | None = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ):
        if method not in {"bm25", "dense", "hybrid"}:
            raise ValueError("method must be bm25, dense, or hybrid")
        self.chunks, self.method = chunks, method
        self.model_name, self.revision = model, revision
        self.counts = [Counter(tokens(c.text)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average_length = sum(self.lengths) / max(len(chunks), 1) or 1
        frequency = Counter(t for count in self.counts for t in count)
        self.idf = {
            t: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for t, n in frequency.items()
        }
        self.encoder = self.embeddings = None
        self._dense_lock = threading.Lock()

    def _bm25(self, question: str) -> list[Hit]:
        scores = []
        for index, count in enumerate(self.counts):
            score = 0.0
            for token in sorted(set(tokens(question))):
                frequency = count[token]
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * self.lengths[index] / self.average_length
                )
                if frequency:
                    score += self.idf[token] * frequency * 2.5 / denominator
            if score > 0:
                scores.append(Hit(self.chunks[index], score))
        return sorted(scores, key=lambda h: (-h.score, h.chunk.id))

    def _dense(self, question: str) -> list[Hit]:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        with self._dense_lock:
            if self.encoder is None:
                self.encoder = SentenceTransformer(
                    self.model_name, revision=self.revision, device="cpu", trust_remote_code=False
                )
                self.embeddings = self.encoder.encode(
                    [c.text for c in self.chunks],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            vector = self.encoder.encode(
                [question], normalize_embeddings=True, show_progress_bar=False
            )[0]
            scores = np.dot(self.embeddings, vector)
        return sorted(
            [Hit(c, float(s)) for c, s in zip(self.chunks, scores)],
            key=lambda h: (-h.score, h.chunk.id),
        )

    def search(self, question: str, top_k: int = 3, expand: int = 0) -> list[Hit]:
        if not question.strip() or len(question) > 2000:
            raise ValueError("question must contain 1–2,000 characters")
        if not 1 <= top_k <= 20 or not 0 <= expand <= 2:
            raise ValueError("top_k must be 1–20; expansion must be 0–2")
        sparse = self._bm25(question) if self.method != "dense" else []
        dense = self._dense(question) if self.method != "bm25" else []
        if self.method == "hybrid":
            # Both rank lists cover the whole corpus. RRF avoids comparing unlike scores.
            scores: Counter = Counter()
            for ranking in [sparse, dense]:
                for rank, hit in enumerate(ranking, 1):
                    scores[hit.chunk.id] += 1 / (60 + rank)
            selected = sorted(
                [Hit(c, scores[c.id]) for c in self.chunks if scores[c.id]],
                key=lambda h: (-h.score, h.chunk.id),
            )[:top_k]
        else:
            selected = (sparse or dense)[:top_k]
        if expand == 0:
            return selected
        # Keep search hits first; expansion never changes their ranking or scores.
        result = list(selected)
        seen = {h.chunk.id for h in result}
        for hit in selected:
            for chunk in self.chunks:
                if (
                    chunk.document_id == hit.chunk.document_id
                    and abs(chunk.ordinal - hit.chunk.ordinal) <= expand
                    and chunk.id not in seen
                ):
                    result.append(Hit(chunk, hit.score, "neighbor"))
                    seen.add(chunk.id)
        return result
