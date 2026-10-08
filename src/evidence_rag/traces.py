"""Durable append-only run events and completed outcomes."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path


class TraceStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, "
                "fingerprint TEXT NOT NULL, question TEXT NOT NULL, "
                "status TEXT NOT NULL, result TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL, "
                "sequence INTEGER NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY(run_id, sequence))"
            )

        os.chmod(path, 0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def start(self, question: str, fingerprint: str) -> str:
        run_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, 'running', NULL)",
                (run_id, fingerprint, question),
            )
        return run_id

    def append(self, run_id: str, event: dict) -> None:
        with self.connect() as db:
            # Serialize writers before reading the next sequence number.
            db.execute("BEGIN IMMEDIATE")
            sequence = db.execute(
                "SELECT COALESCE(MAX(sequence), -1)+1 FROM events WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            db.execute("INSERT INTO events VALUES (?, ?, ?)", (run_id, sequence, json.dumps(event)))

    def finish(self, run_id: str, result: dict) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET status=?, result=? WHERE id=? AND status='running'",
                (result["status"], json.dumps(result), run_id),
            )

    def get(self, run_id: str) -> dict:
        with self.connect() as db:
            row = db.execute(
                "SELECT fingerprint, question, status, result FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            events = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM events WHERE run_id=? ORDER BY sequence", (run_id,)
                )
            ]
        return {
            "id": run_id,
            "fingerprint": row[0],
            "question": row[1],
            "status": row[2],
            "result": json.loads(row[3]) if row[3] else None,
            "events": events,
        }
