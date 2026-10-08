# Architecture

## Query paths

```mermaid
flowchart LR
    U[CLI or browser] --> R[BM25 / MiniLM / RRF]
    R --> P[Passage response]
    R --> F[FlashRAG SequentialPipeline]
    F --> T[Local FLAN-T5 answer]
    R --> A[Bounded Qwen policy]
    A --> S[Search tool]
    A --> D[Read tool]
    S --> R
    D --> I[Immutable chunk index]
    A --> V[Finish and quotation validation]
    A --> L[SQLite run events]
    V --> O[Answer or abstention]
```

The JSON index carries document IDs, chunk IDs, relative source paths, page numbers, ordinals, and a content fingerprint. Rebuilding writes a temporary file and atomically replaces the index. A running server retains its loaded index; it does not hot-reload partial writes.

BM25 is implemented locally with k1=1.5 and b=0.75. Dense search uses normalized MiniLM vectors and exact cosine scoring. Hybrid retrieval fuses full rank lists with RRF constant 60. This implementation is a single-machine exact-search workbench; an ANN index is a separate scale extension.

## Model boundaries

`flashrag` uses the actual pinned FlashRAG `SequentialPipeline`, with injected retrieval, prompt, and local generation adapters. No gold answers enter the pipeline. A 512-token FLAN-T5 input budget is explicit; responses report truncation.

`qwen` and `agent` use the same pinned causal model and citation contract. The static mode reads the initial candidates and makes one answer attempt. The agent initially searches and reads the best candidate, then chooses additional tools. A comparison must account for their different call and context budgets.

The policy receives bounded state: candidates, read text, completed searches, feedback, and remaining calls. The trace remains complete in storage rather than growing indefinitely inside the model prompt. Native function-call envelopes are converted to typed actions. The adapter can close at most two unfinished JSON brackets, infer a finish envelope from exactly answer/citations, and map a source preview to a quote. It never invents strings or argument values; the raw response and normalized action remain visible in the trace.

## Tool and citation invariants

- Only `search`, `read`, and `finish` actions are accepted. Unknown fields/tools are rejected.
- Read IDs must originate from search results in this run. They are aliases, never filesystem paths.
- Repeated queries and reads are rejected. The final model turn permits only `finish`.
- Default maximum: four model calls, at most six executed tools including bootstrap, twelve candidate chunks, and 1,200 visible characters per read.
- A finish answer requires a citation to a previously read chunk, with an exact quotation of at least eight characters, or a span ID selecting exact source text. The service derives canonical document/chunk IDs and resolves selected span IDs into original quotations.
- Quotation validation establishes source provenance. It does **not** prove that the answer logically follows from the quote; semantic entailment remains an evaluation task.
- Schema/quote errors receive bounded feedback. Exhaustion or insufficient evidence returns `unknown` with an abstention reason.
- The 120-second default is a soft deadline checked between calls. It does not interrupt a running PyTorch operation; request cancellation cannot stop inference immediately.

Corpus text is passed as untrusted data. Prompt instructions help the model respect that boundary, while the narrow tool allowlist enforces available capabilities. This is not a claim that the model is immune to prompt injection.

## Run persistence and replay

SQLite stores run status and append-only events, using WAL and serialized event numbering. Events include tool inputs/observations, raw model actions, normalized actions, token usage, validation errors, and the outcome. A failed operation records a failed run; process termination can leave a run marked running.

Replay requires the same corpus fingerprint and retrieval configuration, re-executes search/read observations, and checks their outputs. It makes no policy calls. Replay verifies observations, not the authenticity of an edited SQLite file or the reproducibility of every model decision. Incomplete runs are inspectable but are not automatically resumed.

## HTTP behavior

Two in-flight query slots bound accepted work; excess queries receive 429 and Retry-After. Local generation is serialized around model execution. The server exposes read-only search/chunk tools and run inspection. It accepts no document uploads and executes no shell or external-network tool actions. It has no authentication and should remain bound to localhost or an explicitly protected service boundary.
