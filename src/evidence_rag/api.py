"""Local read-only API with bounded in-flight work and explicit retrieval tools."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .corpus import digest
from .engine import Engine


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)
    expand: int = Field(default=0, ge=0, le=2)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="Evidence RAG", version="0.4.0")
    gate = threading.BoundedSemaphore(2)
    app.state.capacity = gate
    chunk_by_id = {c.id: c for c in engine.retriever.chunks}
    fingerprint = digest(engine.retriever.chunks)

    @app.get("/", response_class=HTMLResponse)
    def home():
        return Path(__file__).with_name("static").joinpath("index.html").read_text()

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "chunks": len(chunk_by_id),
            "corpus_sha256": fingerprint,
            "method": engine.retriever.method,
            "mode": engine.mode,
        }

    def run_bounded(function):
        if not gate.acquire(blocking=False):
            raise HTTPException(
                429, "Both query slots are busy. Try again shortly.", headers={"Retry-After": "1"}
            )
        try:
            return function()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        finally:
            gate.release()

    @app.post("/search")
    def search(query: Query):
        return run_bounded(
            lambda: {
                "evidence": [
                    h.to_dict()
                    for h in engine.retriever.search(query.question, query.top_k, query.expand)
                ]
            }
        )

    @app.get("/chunks/{chunk_id}")
    def read_chunk(chunk_id: str):
        from dataclasses import asdict

        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            raise HTTPException(404, "Chunk not found in the loaded corpus.")
        return asdict(chunk)

    @app.get("/runs/{run_id}")
    def run_trace(run_id: str):
        if engine.agent is None:
            raise HTTPException(404, "Run traces are available in agent and qwen modes.")
        try:
            return engine.agent.store.get(run_id)
        except KeyError as error:
            raise HTTPException(404, "Run not found.") from error

    @app.post("/ask")
    def ask(query: Query):
        return run_bounded(lambda: engine.ask(query.question, query.top_k, query.expand).to_dict())

    return app
