"""Local read-only API with bounded in-flight work and explicit retrieval tools."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .corpus import digest
from .engine import Engine

STATIC = Path(__file__).with_name("static")
WORKBENCH = STATIC / "workbench"
# Pin the reviewed snapshot so public-demo mode never exports a custom index.
DEMO_FINGERPRINT = "d8893c2fd4db4a7d54f93cdb114148d849d98be5e3f97e6e6f554d9b036766d6"
DEMO_FILES = STATIC / "demo"


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)
    expand: int = Field(default=0, ge=0, le=2)


DEMO_MIN_CONFIDENCE = 0.30


def create_app(engine: Engine, *, public_demo: bool = False) -> FastAPI:
    if public_demo and (engine.mode != "passages" or engine.retriever.method != "bm25"):
        raise ValueError("public demo requires BM25 passage retrieval")
    if public_demo:
        engine.min_confidence = max(engine.min_confidence, DEMO_MIN_CONFIDENCE)
    built = (WORKBENCH / "index.html").is_file() and (WORKBENCH / "ui-assets").is_dir()
    if public_demo and not built:
        raise ValueError("public demo requires the built React workbench")
    app = FastAPI(
        title="Evidence RAG", version="0.4.0", openapi_url=None if public_demo else "/openapi.json"
    )
    if built:
        app.mount("/ui-assets", StaticFiles(directory=WORKBENCH / "ui-assets"), name="ui-assets")
    gate = threading.BoundedSemaphore(2)
    app.state.capacity = gate
    chunk_by_id = {c.id: c for c in engine.retriever.chunks}
    fingerprint = digest(engine.retriever.chunks)
    demo_corpus = public_demo and fingerprint == DEMO_FINGERPRINT
    document_count = len({chunk.document_id for chunk in chunk_by_id.values()})

    @app.get("/", response_class=HTMLResponse)
    def home():
        page = WORKBENCH / "index.html" if built else STATIC / "index.html"
        return page.read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "chunks": len(chunk_by_id),
            "documents": document_count,
            "corpus_sha256": fingerprint,
            "method": engine.retriever.method,
            "mode": engine.mode,
            "public_demo": public_demo,
            "demo_corpus": demo_corpus,
        }

    if demo_corpus:
        snapshot = {
            "documents": [
                json.loads(line)
                for line in (DEMO_FILES / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            ],
            "upstream": {
                "name": "FastAPI documentation",
                "repository": "https://github.com/fastapi/fastapi",
                "revision": "0124309edd2a59c8413716739e267c4f4e6e2d14",
                "license": (DEMO_FILES / "FASTAPI-LICENSE.txt").read_text(encoding="utf-8"),
            },
        }

        @app.get("/corpus")
        def corpus():
            return snapshot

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

    if not public_demo:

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
