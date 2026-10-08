"""Ingestion and portable, content-checked indexes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_CHUNKS = 100_000


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    text: str
    ordinal: int
    page: int | None = None


def digest(chunks: list[Chunk]) -> str:
    payload = json.dumps([asdict(c) for c in chunks], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def split_text(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    if size < 10 or not 0 <= overlap < size:
        raise ValueError("chunk size must be >=10 and overlap must be smaller than size")
    words = text.split()
    result = []
    for start in range(0, len(words), size - overlap):
        result.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return result


def ingest(path: Path, size: int = 120, overlap: int = 20) -> list[Chunk]:
    if not path.exists():
        raise ValueError(f"corpus not found: {path}")
    # Validate even when the directory is empty.
    split_text("", size, overlap)
    base = path if path.is_dir() else path.parent
    paths = sorted(path.rglob("*")) if path.is_dir() else [path]
    chunks: list[Chunk] = []
    seen_documents = set()
    for file in paths:
        if file.is_symlink() or not file.is_file():
            continue
        if file.suffix.lower() not in {".txt", ".md", ".pdf", ".jsonl"}:
            continue
        if file.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds 20 MiB: {file.name}")
        source = file.relative_to(base).as_posix()
        records = []
        if file.suffix.lower() == ".jsonl":
            for line_no, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                doc_id = record.get("id")
                text = record.get("text")
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(f"missing document id at {source}:{line_no}")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"missing document text at {source}:{line_no}")
                records.append((doc_id, None, text))
        elif file.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(file)
            if reader.is_encrypted:
                raise ValueError(f"encrypted PDF is not supported: {source}")
            if len(reader.pages) > 500:
                raise ValueError(f"PDF exceeds 500 pages: {source}")
            records = [(source, i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        else:
            records = [(source, None, file.read_text(encoding="utf-8"))]
        local_ids = {r[0] for r in records}
        if file.suffix.lower() == ".jsonl" and len(local_ids) != len(records):
            raise ValueError(f"duplicate document ids in {source}")
        if local_ids & seen_documents:
            raise ValueError(f"duplicate document ids in {source}")
        seen_documents.update(local_ids)
        ordinal = 0
        for doc_id, page, text in records:
            if file.suffix.lower() == ".jsonl":
                ordinal = 0
            for content in split_text(text, size, overlap):
                identity = json.dumps([doc_id, source, page, ordinal, content])
                chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
                chunks.append(Chunk(chunk_id, doc_id, source, content, ordinal, page))
                ordinal += 1
                if len(chunks) > MAX_CHUNKS:
                    raise ValueError("corpus exceeds 100,000 chunks")
    if not chunks:
        raise ValueError("no extractable text; scanned PDFs require external OCR")
    return chunks


def save_index(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "fingerprint": digest(chunks), "chunks": [asdict(c) for c in chunks]}
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_index(path: Path) -> list[Chunk]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError("unsupported index version")
    chunks = [Chunk(**item) for item in payload["chunks"]]
    if not chunks or len(chunks) > MAX_CHUNKS:
        raise ValueError("index must contain 1–100,000 chunks")
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("duplicate chunk ids in index")
    if any(not c.text.strip() or not c.document_id for c in chunks):
        raise ValueError("invalid chunk in index")
    if digest(chunks) != payload.get("fingerprint"):
        raise ValueError("index fingerprint mismatch; rebuild the index")
    return chunks
