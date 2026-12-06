import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evidence_rag import api as api_module
from evidence_rag.api import create_app
from evidence_rag.corpus import ingest
from evidence_rag.engine import Engine
from evidence_rag.retrieval import Retriever


def client():
    app = create_app(Engine(Retriever(ingest(Path("examples/corpus.jsonl")))))
    return TestClient(app)


def test_demo_and_search_read_answer_workflow():
    with client() as api:
        assert "Evidence RAG" in api.get("/").text
        health = api.get("/health").json()
        assert health["chunks"] == 8
        assert health["public_demo"] is False
        query = {"question": "Which database stores Atlas inventory and receipts?", "top_k": 1}
        hit = api.post("/search", json=query).json()["evidence"][0]
        assert api.get("/chunks/" + hit["id"]).json()["document_id"] == "atlas-storage"
        answer = api.post("/ask", json=query).json()
        assert "SQLite" in answer["answer"]
        assert answer["mode"] == "passages"
        assert api.get("/chunks/not-present").status_code == 404


def test_invalid_request_does_not_poison_capacity():
    with client() as api:
        assert api.post("/ask", json={"question": " "}).status_code == 422
        assert api.post("/ask", json={"question": "database", "top_k": 21}).status_code == 422
        assert api.post("/ask", json={"question": "database"}).status_code == 200


def test_overload_rejected_instead_of_unbounded_queue():
    with client() as api:
        gate = api.app.state.capacity
        gate.acquire()
        gate.acquire()
        try:
            response = api.post("/ask", json={"question": "database"})
            assert response.status_code == 429
            assert response.headers["retry-after"] == "1"
            assert api.get("/health").status_code == 200
        finally:
            gate.release()
            gate.release()
        assert api.post("/ask", json={"question": "database"}).status_code == 200


def test_built_workbench_serves_its_bundled_assets(monkeypatch, tmp_path):
    assets = tmp_path / "ui-assets"
    assets.mkdir()
    (assets / "index-123.js").write_text("const workbench = true;", encoding="utf-8")
    (tmp_path / "index.html").write_text(
        '<script type="module" src="/ui-assets/index-123.js"></script>', encoding="utf-8"
    )
    monkeypatch.setattr(api_module, "WORKBENCH", tmp_path, raising=False)
    with client() as api:
        assert "/ui-assets/index-123.js" in api.get("/").text
        assert api.get("/ui-assets/index-123.js").text == "const workbench = true;"
        assert api.get("/ui-assets/not-found.js").status_code == 404


def test_public_demo_only_exposes_workbench_and_query_api(monkeypatch, tmp_path):
    (tmp_path / "ui-assets").mkdir()
    (tmp_path / "index.html").write_text("Evidence RAG", encoding="utf-8")
    monkeypatch.setattr(api_module, "WORKBENCH", tmp_path, raising=False)
    engine = Engine(Retriever(ingest(Path("examples/corpus.jsonl"))))
    with TestClient(create_app(engine, public_demo=True)) as api:
        assert api.get("/").status_code == 200
        health = api.get("/health").json()
        assert health["mode"] == "passages"
        assert health["public_demo"] is True
        assert api.post("/ask", json={"question": "Atlas inventory"}).status_code == 200
        for route in ("/docs", "/redoc", "/openapi.json", "/chunks/atlas-storage:0", "/runs/1"):
            assert api.get(route).status_code == 404
        assert api.post("/search", json={"question": "Atlas"}).status_code == 404


def test_public_demo_refuses_a_model_backed_engine():
    engine = Engine(Retriever(ingest(Path("examples/corpus.jsonl"))))
    engine.mode = "agent"
    with pytest.raises(ValueError, match="BM25 passage"):
        create_app(engine, public_demo=True)


def test_vague_question_returns_no_evidence_instead_of_a_random_passage(monkeypatch, tmp_path):
    (tmp_path / "ui-assets").mkdir()
    (tmp_path / "index.html").write_text("Evidence RAG", encoding="utf-8")
    monkeypatch.setattr(api_module, "WORKBENCH", tmp_path, raising=False)
    fixture = Path("src/evidence_rag/static/demo/corpus.jsonl")
    engine = Engine(Retriever(ingest(fixture)))
    with TestClient(create_app(engine, public_demo=True)) as api:
        vague = api.post("/ask", json={"question": "what else?"}).json()
        assert vague["evidence"] == []
        assert "No confident match" in vague["answer"]
        useful = api.post("/ask", json={"question": "Beacon cache expiry"}).json()
        assert useful["evidence"][0]["document_id"] == "beacon-cache"


def test_demo_corpus_endpoint_lists_every_reviewed_document(monkeypatch, tmp_path):
    (tmp_path / "ui-assets").mkdir()
    (tmp_path / "index.html").write_text("Evidence RAG", encoding="utf-8")
    monkeypatch.setattr(api_module, "WORKBENCH", tmp_path, raising=False)
    fixture = Path("src/evidence_rag/static/demo/corpus.jsonl")
    engine = Engine(Retriever(ingest(fixture)))
    with TestClient(create_app(engine, public_demo=True)) as api:
        health = api.get("/health").json()
        assert health["documents"] >= 75
        assert health["chunks"] > health["documents"]
        assert health["demo_corpus"] is True
        corpus = api.get("/corpus")
        assert corpus.status_code == 200
        expected = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
        assert corpus.json()["documents"] == expected
        assert "Sebastián Ramírez" in corpus.json()["upstream"]["license"]
        question = {"question": "How do I run FastAPI with multiple Uvicorn workers?", "top_k": 1}
        hit = api.post("/ask", json=question).json()["evidence"][0]
        assert hit["document_id"] == "fastapi/deployment/server-workers"


def test_corpus_export_is_not_available_for_local_or_custom_indexes(monkeypatch, tmp_path):
    (tmp_path / "ui-assets").mkdir()
    (tmp_path / "index.html").write_text("Evidence RAG", encoding="utf-8")
    monkeypatch.setattr(api_module, "WORKBENCH", tmp_path, raising=False)
    chunks = ingest(Path("examples/corpus.jsonl"))
    with client() as local:
        assert local.get("/corpus").status_code == 404
    chunks[0] = replace(chunks[0], text="Custom content")
    with TestClient(create_app(Engine(Retriever(chunks)), public_demo=True)) as custom:
        assert custom.get("/health").json()["demo_corpus"] is False
        assert custom.get("/corpus").status_code == 404
