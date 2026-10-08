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

Open **http://127.0.0.1:8000**. The default demo returns passages and needs no model downloads or API keys.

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

The container uses an unprivileged account. An optional research image includes local-model dependencies:

```bash
docker build --target research -t evidence-rag:research .
docker run --rm -p 127.0.0.1:8000:8000 evidence-rag:research
```

Use `--mode agent` in the container command to select the agent. Model inference on a small CPU is considerably slower than the passage demo. The HTTP service is intended for local use; its two in-flight query slots reject overload with HTTP 429.

## Design and verification

- [Architecture and invariants](docs/architecture.md)
- [Demo walkthroughs and API tools](docs/demo.md)
- [Evaluation methodology](docs/evaluation.md)
- [Recorded results](docs/results.md)

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -q
```

CI runs offline tests on Python 3.11/3.12 and a container smoke test. Model execution has a separate manual workflow to keep ordinary pushes lightweight.

Built with [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG), PyTorch, Hugging Face Transformers, Sentence Transformers, FastAPI, and SQLite. Public benchmark attribution is recorded by the importer. The original example corpus and application code use the MIT license.
