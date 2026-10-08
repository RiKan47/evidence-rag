"""Download a recorded HotpotQA validation slice without exposing gold labels to retrieval."""

import argparse
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=40)
parser.add_argument("--output", type=Path, default=Path("work/hotpot"))
args = parser.parse_args()
if not 10 <= args.count <= 100:
    parser.error("count must be 10–100 for this pilot importer")
url = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
    f"&config=distractor&split=validation&offset=0&length={args.count}"
)
with urllib.request.urlopen(url, timeout=60) as response:
    raw = response.read()
rows = json.loads(raw)["rows"]
if len(rows) != args.count:
    raise ValueError("download returned an unexpected number of rows")
documents, questions = {}, []
for entry in rows:
    row = entry["row"]
    by_title = {}
    for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
        text = title + ": " + " ".join(sentences)
        doc_id = hashlib.sha256(text.encode()).hexdigest()[:24]
        documents[doc_id] = {"id": doc_id, "text": text}
        by_title[title] = doc_id
    evidence_ids = sorted({by_title[title] for title in row["supporting_facts"]["title"]})
    questions.append(
        {
            "id": row["id"],
            "question": row["question"],
            "answers": [row["answer"]],
            "evidence_ids": evidence_ids,
            "type": row["type"],
            "level": row["level"],
        }
    )
args.output.mkdir(parents=True, exist_ok=True)


def write(name, values):
    data = "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values)
    (args.output / name).write_text(data, encoding="utf-8")
    return hashlib.sha256(data.encode()).hexdigest()


checksums = {"corpus.jsonl": write("corpus.jsonl", documents.values())}
midpoint = len(questions) // 2
checksums["development.jsonl"] = write("development.jsonl", questions[:midpoint])
checksums["evaluation.jsonl"] = write("evaluation.jsonl", questions[midpoint:])
manifest = {
    "source_url": url,
    "retrieved_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "response_sha256": hashlib.sha256(raw).hexdigest(),
    "file_sha256": checksums,
    "questions": len(questions),
    "documents": len(documents),
    "scope": "first validation rows; development/evaluation split by position, not random; "
    "corpus pools all downloaded distractor contexts rather than full Wikipedia; "
    "no original training results are reproduced",
    "attribution": "HotpotQA (Yang et al., EMNLP 2018); source passages derive from Wikipedia. "
    "See https://hotpotqa.github.io/ and dataset card for licensing before redistributing.",
}
(args.output / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
