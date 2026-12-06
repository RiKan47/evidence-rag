import json
from pathlib import Path

import pytest

from evidence_rag.corpus import Chunk, ingest, load_index, save_index, split_text
from evidence_rag.engine import Engine
from evidence_rag.retrieval import Retriever


def test_chunk_boundaries_and_overlap():
    words = [f"w{i}" for i in range(25)]
    chunks = split_text(" ".join(words), 10, 2)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[-1].split()[-1] == "w24"
    assert len(chunks) == 3
    with pytest.raises(ValueError):
        split_text("text", 10, 10)


def test_index_roundtrip_and_tamper_detection(tmp_path):
    chunks = ingest(Path("examples/corpus.jsonl"))
    path = tmp_path / "index.json"
    save_index(path, chunks)
    assert load_index(path) == chunks
    payload = json.loads(path.read_text())
    payload["chunks"][0]["text"] = "changed"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="fingerprint"):
        load_index(path)


def test_duplicate_document_ids_rejected(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"id":"a","text":"one"}\n{"id":"a","text":"two"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        ingest(path)


def test_empty_and_scanned_corpus_rejected(tmp_path):
    with pytest.raises(ValueError, match="no extractable"):
        ingest(tmp_path)


def test_search_handles_oov_and_preserves_source():
    engine = Engine(Retriever(ingest(Path("examples/corpus.jsonl"))))
    result = engine.ask("Which database stores Atlas inventory and receipts?", 1)
    assert result.evidence[0]["document_id"] == "atlas-storage"
    assert "SQLite" in result.answer
    assert result.mode == "passages"
    assert engine.ask("zzzzunknownterm").evidence == []


def test_expansion_stays_inside_document_and_deduplicates():
    chunks = [
        Chunk("a0", "a", "a.txt", "cache expiry", 0),
        Chunk("a1", "a", "a.txt", "sixty seconds", 1),
        Chunk("b0", "b", "b.txt", "unrelated", 0),
    ]
    hits = Retriever(chunks).search("cache", 1, 1)
    assert [h.chunk.id for h in hits] == ["a0", "a1"]
    assert hits[1].origin == "neighbor"


@pytest.mark.parametrize(
    "question,k,expand", [("", 1, 0), ("x", 0, 0), ("x", 1, 3), ("x" * 2001, 1, 0)]
)
def test_query_bounds(question, k, expand):
    with pytest.raises(ValueError):
        Retriever(ingest(Path("examples/corpus.jsonl"))).search(question, k, expand)


def test_discourse_words_do_not_match_unrelated_passages():
    retriever = Retriever(ingest(Path("examples/corpus.jsonl")))

    assert retriever.search("what else?") == []
    assert retriever.search("tell me something") == []
    assert (
        retriever.search("which database stores atlas inventory")[0].chunk.document_id
        == "atlas-storage"
    )
