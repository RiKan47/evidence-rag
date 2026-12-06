"""Refresh the reviewed demo snapshot from a pinned upstream FastAPI commit."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "0124309edd2a59c8413716739e267c4f4e6e2d14"
RAW = f"https://raw.githubusercontent.com/fastapi/fastapi/{REVISION}"
TREE = f"https://api.github.com/repos/fastapi/fastapi/git/trees/{REVISION}?recursive=1"
GUIDES = re.compile(r"docs/en/docs/(tutorial|advanced|deployment|how-to)/[^/]+\.md$")


def read(url: str) -> str:
    with urlopen(url, timeout=20) as response:
        return response.read().decode("utf-8")


def document(path: str) -> dict[str, str]:
    section, filename = path.split("/")[-2:]
    text = re.sub(r"```.*?```", "", read(f"{RAW}/{path}"), flags=re.DOTALL)
    text = re.sub(r"\{!.*?!\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\*.*?\*\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^\n)]*\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Drop documentation chrome (tab markers, admonition labels, HTML comments).
    text = re.sub(r"^\s*///.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*(?:!!!|===).*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\s*#[^}]*\}", "", text)
    # Plain text only: emphasis markers are noise in a retrieval corpus.
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.*?)(?<=\S)\*(?![\w*])", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"<[^>]{1,120}>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return {"id": f"fastapi/{section}/{Path(filename).stem}", "text": text.strip()}


def main() -> None:
    tree = json.loads(read(TREE))
    if tree["truncated"]:
        raise RuntimeError("Upstream tree was truncated")
    paths = sorted(item["path"] for item in tree["tree"] if GUIDES.fullmatch(item["path"]))
    examples = ROOT / "examples/corpus.jsonl"
    original = [json.loads(line) for line in examples.read_text(encoding="utf-8").splitlines()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        docs = original + [doc for doc in pool.map(document, paths) if doc["text"]]
    output = ROOT / "src/evidence_rag/static/demo"
    output.mkdir(parents=True, exist_ok=True)
    (output / "corpus.jsonl").write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs), encoding="utf-8"
    )
    (output / "FASTAPI-LICENSE.txt").write_text(read(f"{RAW}/LICENSE"), encoding="utf-8")
    print(f"Wrote {len(docs)} documents from the examples and FastAPI {REVISION}.")


if __name__ == "__main__":
    main()
