from pathlib import Path

from fastapi.testclient import TestClient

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
        assert api.get("/health").json()["chunks"] == 8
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
