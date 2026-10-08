# Demonstrations

## 1. Follow a source from search to answer

```bash
evidence-rag index examples/corpus.jsonl
evidence-rag serve
```

Open the browser and ask “Which database stores Atlas inventory and receipts?” Expand a source card. It should identify `atlas-storage` and preserve the original passage. The passage mode displays copied text; select a model mode at server startup to generate an answer.

Use the tools directly:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -H 'Content-Type: application/json' \
  -d '{"question":"Which database stores Atlas inventory and receipts?","top_k":1}' \
  http://127.0.0.1:8000/search
```

Copy a returned chunk ID into `/chunks/ID`. This route reads only the loaded corpus. Submit the same question to `/ask` to inspect timing and evidence.

## 2. Inspect an agent decision

```bash
evidence-rag ask "Which database stores Atlas inventory and receipts?" \
  --mode agent --top-k 2 --max-steps 4
```

Look for `status`, `stop_reason`, `citations`, `usage`, and `trace_id`. Trace events show which tools were executed, what text was visible, and any rejected action. If the small model fails the quotation contract, the outcome is abstention rather than acceptance of an invented citation.

```bash
evidence-rag replay RUN_ID --index work/index.json --trace-db work/traces.sqlite3
```

Replay should report verified tool observations and zero model calls. Rebuild with changed text and replay against that new index to see the fingerprint rejection.

The browser displays quotations and run traces in model-agent modes. `/runs/RUN_ID` returns persisted events even after restarting against the same trace database.

## 3. Show retrieval versus answer quality

```bash
python scripts/compare.py --research
```

Open the generated HTML reports. Compare no-retrieval, BM25, dense, and hybrid results on identical fixture questions. Finding all labelled passages can coexist with incorrect generated answers. Inspect the two-document case and the negation case rather than relying only on averages.

## 4. Use a public multi-hop pilot

```bash
python scripts/prepare_hotpot.py --count 40
evidence-rag index work/hotpot/corpus.jsonl --output work/hotpot/index.json
evidence-rag evaluate work/hotpot/evaluation.jsonl --index work/hotpot/index.json \
  --mode qwen --method hybrid --output results/hotpot-static
evidence-rag evaluate work/hotpot/evaluation.jsonl --index work/hotpot/index.json \
  --mode agent --method hybrid --output results/hotpot-agent
python scripts/compare_reports.py results/hotpot-static/report.json \
  results/hotpot-agent/report.json
```

These model commands can take substantial time on a two-core CPU. The importer writes dataset/source hashes and distinct development/evaluation files. Preserve those files between comparisons instead of silently downloading a changed slice.

## 5. Exercise failure boundaries

```bash
pytest -q tests/test_agent.py tests/test_traces.py tests/test_api.py
```

The tests cover fabricated quotes, unread citations, arbitrary read paths, unknown actions, repeated calls, exhausted budgets, concurrent trace writes, overload rejection, and changed-corpus replay. They validate the harness using scripted decisions; they do not establish a real model's adversarial success rate.
