# Evaluation methodology

## Separate the questions being measured

1. Did retrieval expose labelled source documents? Record evidence recall and all-evidence coverage.
2. Did the answer match accepted answers? Record normalized EM and token F1.
3. Did the agent cite labelled sources? Record cited-evidence recall separately from retrieved evidence.
4. Did the harness accept an answer or abstain? Record answered rate and EM among answered cases.
5. What did it cost to execute? Record model/tool calls, input/output tokens, per-case time, and startup scope.

Source quotations passing the harness are not a hallucination-rate measurement. EM/F1 also do not measure factual support directly. Semantic support needs calibrated human or model grading with a clear rubric.

## Dataset contracts and leakage boundaries

Corpus JSONL contains unique `id` and `text`. Questions contain unique `id`, `question`, `answers`, and `evidence_ids`. Scoring labels are read only by the evaluator, after asking the engine. Invalid or empty datasets fail before a successful report is written.

The fictional eight-document, ten-question set is a development smoke fixture. It cannot establish research accuracy or a general advantage for hybrid retrieval.

The HotpotQA importer records the exact downloaded response hash and output-file hashes. It pools the first selected validation questions' ten distractor contexts into one corpus, deduplicating identical titled passages. Half the questions become development and half evaluation by position. This is a small, nonrandom pilot over a pooled distractor corpus, not original full-Wikipedia evaluation or a reproduction of the Adobe team's training results. Do not tune on the evaluation portion or generalize its accuracy to the full benchmark.

Downloaded passages and raw benchmark predictions stay in ignored `work/` and `results/` directories. Check the original dataset and Wikipedia licensing before redistributing corpus text. The importer includes benchmark attribution and source references.

## Comparisons

FLAN-T5 FlashRAG and Qwen agent runs use different models. Comparing them characterizes systems, but cannot isolate a tool-loop effect. For that question compare `qwen` and `agent`, which share checkpoint, retrieval method, and citation validation. Record their different context exposure and call budgets; the agent has more opportunities to search and more compute.

`compare_reports.py` requires identical corpus and dataset hashes and joins predictions by case ID. It reports candidate-minus-baseline differences with seeded paired bootstrap intervals. These intervals concern only the evaluated slice; they exclude dataset-selection bias, repeated-prompt tuning, and model-run variation. Tiny slices have wide uncertainty.

## Runtime scope

Per-case latency includes retrieval and answering. Engine/model startup is excluded; the comparison runner records it separately. The first dense query includes encoder initialization and corpus encoding. First downloads, CPU contention, context size, and device affect timings. A ten-case p95 is a diagnostic, not a capacity estimate.

The model adapter runs deterministic decoding, pinned model revisions, and two PyTorch CPU threads. Deterministic decoding does not guarantee identical results across hardware or library versions. Reports record versions and whether the source checkout was dirty.

## Next experiments

Expand the frozen evaluation set; add missing-evidence and contradictory-document cases; measure injection-induced tool errors with a real model; calibrate an entailment grader against human labels; and test a larger local policy with the same call/token budgets. Preserve failed runs and baseline parity rather than selecting only successful demonstrations.
