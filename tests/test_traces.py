from concurrent.futures import ThreadPoolExecutor

from evidence_rag.traces import TraceStore


def test_parallel_events_are_not_lost(tmp_path):
    store = TraceStore(tmp_path / "runs.db")
    run = store.start("question", "fingerprint")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: store.append(run, {"kind": "test", "i": i}), range(20)))
    events = store.get(run)["events"]
    assert len(events) == 20
    assert {e["i"] for e in events} == set(range(20))
