# Recorded results

These are small recorded experiments, not a general accuracy or capacity claim. Aggregate manifests are in [recorded-summaries.json](artifacts/recorded-summaries.json); scripts retain full predictions locally in `results/`. All runs used two logical CPU cores, Python 3.11, pinned local checkpoints, and no paid inference API.

## Fictional development fixtures

Ten hand-written questions exercise the eight example documents. Source revision: `fcbc41c`; working tree clean. These fixtures were used during development and are not independent evaluation data.

| Mode | Retrieval | Answer EM | Token F1 | Evidence recall | Median query ms |
|---|---|---:|---:|---:|---:|
| Passages | BM25 | 0% | 0.118 | 100% | 0.05 |
| FlashRAG / FLAN-T5 | Disabled | 10% | 0.100 | 0% | 122 |
| FlashRAG / FLAN-T5 | BM25 | 40% | 0.660 | 100% | 267 |
| FlashRAG / FLAN-T5 | Dense | 40% | 0.660 | 100% | 307 |
| FlashRAG / FLAN-T5 | Hybrid | 40% | 0.660 | 100% | 354 |

Passage mode copies a chunk rather than generating a short answer, so its answer EM is diagnostic rather than a comparable generation score. Dense search includes first-query encoder loading and corpus encoding; engine initialization is excluded. These timings are neither isolated load tests nor service latency guarantees.

## Public multi-hop slice

The importer recorded the first forty HotpotQA distractor validation rows, pooled their documents into a 496-chunk corpus, and split them by position into twenty development and twenty evaluation questions. This is a small deterministic slice, not the official full benchmark or an all-Wikipedia retrieval setting. Gold answers and evidence IDs enter evaluation only.

| Split | Cases | Hybrid FLAN-T5 EM | Token F1 | Evidence recall | All evidence found |
|---|---:|---:|---:|---:|---:|
| Development | 20 | 25% | 0.345 | 67.5% | 40% |
| Evaluation | 20 | 25% | 0.407 | 77.5% | 55% |

The development manifest records `b7595f8`, and evaluation records `ed8113e`. Both record a dirty working tree because development continued during the runs. Their manifests preserve that limitation; these are development observations rather than clean-release reproductions. Exact corpus and question hashes are included in the aggregate artifact. The source importer and commands are described in [evaluation.md](evaluation.md).

## Matched agent pilot

The same first two evaluation questions were tried with one-shot Qwen and the bounded agent, both using Qwen2.5-0.5B-Instruct and hybrid retrieval. Both abstained on both cases: EM and F1 were zero; evidence recall was 75%. Mean model calls were one for one-shot and three for the agent. The paired bootstrap found no difference on these two cases; such a tiny sample cannot establish equivalence or improvement.

These runs record `ab129b2` with a dirty working tree and precede the source-span citation change. They expose malformed actions, repeated tools, and budget exhaustion. They are not measurements of final-release model quality. Median elapsed time was about 120–122 seconds under concurrent CPU activity; an in-flight model call exceeded the soft deadline. The deadline is checked between operations, not a hard interrupt of a PyTorch kernel.

## Release checks

At `7e2e69b`, all 37 local tests passed, including the installed FlashRAG adapter tests. GitHub Actions also passed its offline test and demo-container jobs. Both demo and research Docker images built; the research image generated a real local FLAN-T5 answer and created its SQLite trace store as the non-root application user.

A real Qwen one-shot request at that revision retrieved the correct SQLite evidence but emitted malformed citation JSON and abstained. Replay verified both tool observations and retrieval configuration without another model call. An earlier bounded-agent diagnostic produced an accepted SQLite answer with a source quotation after rejecting a duplicate read; that is one working example, not an accuracy estimate. Scripted policy tests cover exact quotes, source-span resolution, invalid or unread citations, exhausted budgets, replay mismatch, and concurrent trace writes.

The completed deliverable is the inspectable retrieval, agent, trace, and evaluation workbench. A larger or constrained-decoding policy and a controlled, larger paired evaluation remain useful next experiments. Current results do not establish an agent accuracy gain.
