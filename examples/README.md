# Example data

The corpus is eight original, fictional service descriptions written for this demo. The ten labelled questions are development fixtures, not an independent research benchmark. They include direct lookups, paraphrases, a negation question, and one two-document question. No Adobe report, private email, customer trace, or external paper is included.

JSONL corpus rows require a unique string `id` and nonempty `text`. Evaluation rows require unique `id`, `question`, a nonempty list of `answers`, and nonempty `evidence_ids` referencing document IDs in the corpus. These labels are used only for scoring; the answering pipeline receives the question and corpus, not the gold labels.
