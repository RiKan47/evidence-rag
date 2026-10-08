import argparse
import json
from pathlib import Path

from evidence_rag.comparison import compare_reports

parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
parser.add_argument("candidate", type=Path)
parser.add_argument("--output", type=Path, default=Path("results/paired-comparison.json"))
args = parser.parse_args()
result = compare_reports(args.baseline, args.candidate)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
