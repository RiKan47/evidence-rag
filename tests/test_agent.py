import json
from pathlib import Path

import pytest

from evidence_rag.agent import AgentRunner, parse_action, replay
from evidence_rag.corpus import Chunk, ingest
from evidence_rag.retrieval import Retriever
from evidence_rag.traces import TraceStore


class ScriptedPolicy:
    def __init__(self, actions):
        self.actions = iter(actions)

    def act(self, question, observation):
        action = next(self.actions)
        return json.dumps(action), {"input_tokens": 10, "output_tokens": 5}


def runner(tmp_path, actions, max_steps=4):
    retriever = Retriever(ingest(Path("examples/corpus.jsonl")))
    return AgentRunner(
        retriever, TraceStore(tmp_path / "runs.db"), ScriptedPolicy(actions), max_steps=max_steps
    )


def finish(quote="Atlas stores inventory and receipts in one SQLite transaction."):
    return {"tool": "finish", "answer": "SQLite", "citations": [{"chunk_id": "c1", "quote": quote}]}


def test_cited_answer_is_durable_and_replay_needs_no_policy(tmp_path):
    agent = runner(tmp_path, [finish()])
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "answered"
    assert result["citations"][0]["document_id"] == "atlas-storage"
    assert result["usage"]["model_calls"] == 1
    assert result["usage"]["tool_calls"] == 2
    assert agent.store.get(result["trace_id"])["result"]["answer"] == "SQLite"
    assert replay(agent.store, result["trace_id"], agent.retriever)["verified_tool_events"] == 2


def test_fabricated_quote_cannot_be_accepted(tmp_path):
    agent = runner(tmp_path, [finish("The database is PostgreSQL.")], max_steps=1)
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "abstained"
    assert result["stop_reason"] == "step_budget"
    assert result["citations"] == []


def test_source_span_resolves_exact_read_text(tmp_path):
    action = {
        "tool": "finish",
        "answer": "SQLite",
        "citations": [{"chunk_id": "c1", "span_id": "s1"}],
    }
    agent = runner(tmp_path, [action])
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "answered"
    assert result["citations"][0]["quote"] == (
        "Atlas stores inventory and receipts in one SQLite transaction."
    )
    assert replay(agent.store, result["trace_id"], agent.retriever)["verified_tool_events"] == 2


def test_invented_span_id_cannot_be_accepted(tmp_path):
    action = {
        "tool": "finish",
        "answer": "SQLite",
        "citations": [{"chunk_id": "c1", "span_id": "s999"}],
    }
    agent = runner(tmp_path, [action], max_steps=1)
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "abstained"


def test_read_cannot_access_an_arbitrary_path(tmp_path):
    agent = runner(tmp_path, [{"tool": "read", "chunk_id": "/etc/passwd"}, finish()], max_steps=2)
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "answered"
    assert any(e["kind"] == "validation_error" for e in result["trace"])
    assert result["usage"]["tool_calls"] == 2


def test_unknown_tools_and_extra_fields_rejected():
    with pytest.raises(ValueError):
        parse_action('{"tool":"shell","command":"anything"}')
    with pytest.raises(ValueError):
        parse_action('{"tool":"search","query":"cache","command":"anything"}')


def test_native_function_call_format_is_validated():
    action = parse_action('<tool_call>{"name":"search","arguments":{"query":"cache"}}</tool_call>')
    assert action.query == "cache"
    with pytest.raises(ValueError):
        parse_action('{"name":"search","arguments":{"query":"cache","tool":"read"}}')


def test_provider_normalization_preserves_quote_values():
    raw = (
        '<tool_call>{"name":"finish","arguments":{"answer":"SQLite","citations":'
        '[{"chunk_id":"c1","document_id":"atlas-storage",'
        '"preview":"Atlas stores inventory in SQLite."}]}'
    )
    action = parse_action(raw)
    assert action.answer == "SQLite"
    assert action.citations[0].quote == "Atlas stores inventory in SQLite."
    with pytest.raises(ValueError):
        parse_action('{"tool":"search","query":"unfinished')


def test_budget_terminates_repeated_searches(tmp_path):
    agent = runner(tmp_path, [{"tool": "search", "query": "SQLite"}] * 2, max_steps=2)
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "abstained"
    assert result["usage"]["model_calls"] == 2
    assert result["usage"]["tool_calls"] == 3


def test_replay_rejects_changed_corpus(tmp_path):
    agent = runner(tmp_path, [finish()])
    result = agent.run("Which database stores Atlas inventory and receipts?")
    altered = Retriever([Chunk("new", "new", "new.txt", "SQLite", 0)])
    with pytest.raises(ValueError, match="different corpus"):
        replay(agent.store, result["trace_id"], altered)


def test_replay_rejects_different_retrieval_configuration(tmp_path):
    agent = runner(tmp_path, [finish()])
    result = agent.run("Which database stores Atlas inventory and receipts?")
    changed = Retriever(agent.retriever.chunks, method="hybrid")
    with pytest.raises(ValueError, match="retrieval configuration"):
        replay(agent.store, result["trace_id"], changed)


def test_execution_failure_is_recorded(tmp_path):
    agent = runner(tmp_path, [])
    with pytest.raises(StopIteration):
        agent.run("Which database stores Atlas inventory and receipts?")
    with agent.store.connect() as db:
        assert db.execute("SELECT status FROM runs").fetchone()[0] == "failed"


def test_no_evidence_stops_before_any_model_call(tmp_path):
    agent = runner(tmp_path, [])
    result = agent.run("zzzzunknownterm")
    assert result["stop_reason"] == "no_evidence"
    assert result["usage"]["model_calls"] == 0


def test_unread_search_result_cannot_be_cited(tmp_path):
    action = {
        "tool": "finish",
        "answer": "idempotency",
        "citations": [
            {"chunk_id": "c2", "quote": "Retrying the same key returns the saved receipt"}
        ],
    }
    agent = runner(tmp_path, [action], max_steps=1)
    result = agent.run("Which database stores Atlas inventory and receipts?")
    assert result["status"] == "abstained"
    assert any("not read" in e.get("message", "") for e in result["trace"])


def test_repeated_search_is_rejected_before_execution(tmp_path):
    query = "Which database stores Atlas inventory and receipts?"
    agent = runner(tmp_path, [{"tool": "search", "query": query}, finish()], max_steps=2)
    result = agent.run(query)
    assert result["status"] == "answered"
    assert result["usage"]["tool_calls"] == 2
    assert any("already searched" in e.get("message", "") for e in result["trace"])
