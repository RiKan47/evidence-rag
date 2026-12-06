# Evidence RAG

A local document QA workbench with evidence-seeking agents, inspectable tool decisions, and reproducible evaluation reports.

Ask a question, inspect the retrieved passages and source quotations, then replay the tool observations without making another model call. Compare a bounded agent against static retrieval and no-retrieval baselines on the same questions.

## Quick start

Python 3.11 and [uv](https://docs.astral.sh/uv/) are used for the tested setup.

```bash
uv venv --python 3.11
uv pip install --python .venv/bin/python -r requirements/base.txt
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
evidence-rag index examples/corpus.jsonl
evidence-rag serve
```

Open **http://127.0.0.1:8000**. The default demo returns passages and needs no model downloads or API keys. The Python-only setup serves a minimal fallback page. To use the React/TypeScript workbench locally, build it before starting (or restarting) the API:

```bash
npm ci --prefix web
npm run build --prefix web
```

Use Node 24.15+ on the Node 24 line. For frontend development, keep FastAPI running at port 8000 and run `npm run dev --prefix web`. Vite proxies `/ask` and `/health` to FastAPI. The workbench keeps a per-tab question history; questions are independent, not model conversation history.

```bash
evidence-rag ask "Which database stores Atlas inventory and receipts?"
```

## Local models and agents

Install the pinned CPU research environment:

```bash
uv pip install --python .venv/bin/python -r requirements/research.txt
```

The first model run downloads public weights; subsequent runs reuse the local cache. No paid provider is called.

```bash
# FlashRAG SequentialPipeline with a small local answer model
evidence-rag ask "Which database stores Atlas inventory and receipts?" --mode flashrag

# An evidence-seeking tool loop; every accepted citation must quote a read chunk
evidence-rag ask "Which database stores Atlas inventory and receipts?" --mode agent --max-steps 4

# Inspect agent runs and citations in the browser
evidence-rag serve --mode agent
```

| Mode | Behavior | Model |
|---|---|---|
| `passages` | Returns the top passage | None |
| `flashrag` | Static retrieval → FlashRAG → answer | FLAN-T5-small |
| `qwen` | Static context with one structured-answer attempt | Qwen2.5-0.5B-Instruct |
| `agent` | Bounded search/read/finish decisions | Same Qwen checkpoint |

Retrieval methods are `bm25`, `dense`, and `hybrid` (reciprocal-rank fusion). Dense retrieval uses a pinned MiniLM encoder. `--expand 1` adds neighboring chunks in passage/FlashRAG modes. Agents choose explicit reads instead.

## Evaluate and compare

```bash
evidence-rag evaluate examples/questions.jsonl --mode flashrag --output results/flashrag
python scripts/compare.py --research

# Recorded public multi-hop data; gold labels stay outside retrieval
python scripts/prepare_hotpot.py --count 40
evidence-rag index work/hotpot/corpus.jsonl --output work/hotpot/index.json
evidence-rag evaluate work/hotpot/evaluation.jsonl --index work/hotpot/index.json \
  --mode flashrag --method hybrid --output results/hotpot
```

Each run writes `report.json` and a standalone `report.html`, with per-question predictions, evidence coverage, answer EM/F1, timing, corpus/dataset hashes, source commit, and model revisions. Agent runs also record decisions, token counts, tool calls, abstention, and cited-evidence coverage. The fictional examples are smoke tests; the public pilot's scope is recorded separately.

See [evaluation](docs/evaluation.md), [measured results](docs/results.md), and [demonstrations](docs/demo.md).

## Docker

```bash
docker build -t evidence-rag:demo .
docker run --rm -p 127.0.0.1:8000:8000 evidence-rag:demo
```

The container bundles the React workbench and uses an unprivileged account. For a restricted, hosted version of the demo, see the [live demo runbook](docs/live-demo.md). An optional research image includes local-model dependencies:

```bash
docker build --target research -t evidence-rag:research .
docker run --rm -p 127.0.0.1:8000:8000 evidence-rag:research
```

Use `--mode agent` in the container command to select the agent. Model inference on a small CPU is considerably slower than the passage demo. The HTTP service is intended for local use; its two in-flight query slots reject overload with HTTP 429.

## Hosted demo dataset

The `public-demo` image indexes 102 documents (698 chunks): the FastAPI documentation at a pinned commit plus the eight fictional examples. Rebuild the snapshot with `python scripts/prepare_demo_corpus.py`; the FastAPI text is MIT-licensed and its license ships beside the snapshot.

Public-demo mode adds two boundaries that the local workbench does not need. A BM25 confidence floor rejects vague questions ("what else?") instead of returning a weak passage, and `/corpus` exposes the snapshot only when the loaded index matches the reviewed fingerprint. See [docs/live-demo.md](docs/live-demo.md).

## Design and verification

- [Architecture and invariants](docs/architecture.md)
- [Demo walkthroughs and API tools](docs/demo.md)
- [Evaluation methodology](docs/evaluation.md)
- [Recorded results](docs/results.md)

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -q
npm ci --prefix web
npm test --prefix web
npm run build --prefix web
```

CI runs offline tests on Python 3.11/3.12, React tests and type checking, and a container smoke test. Model execution has a separate manual workflow to keep ordinary pushes lightweight.

Built with [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG), PyTorch, Hugging Face Transformers, Sentence Transformers, FastAPI, and SQLite. Public benchmark attribution is recorded by the importer. The original example corpus and application code use the MIT license.
