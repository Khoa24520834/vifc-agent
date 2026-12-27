"""Cache SQLite cho mọi lời gọi LLM. Khoá = SHA-256 của (model, system, prompt, schema, tham số).

Chạy lại cùng một thí nghiệm sẽ đọc từ cache: không tốn tiền và cho kết quả giống hệt.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path


class LLMCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache ("
                " key TEXT PRIMARY KEY, model TEXT, tag TEXT, response TEXT NOT NULL,"
                " prompt_tokens INTEGER, output_tokens INTEGER, thinking_tokens INTEGER,"
                " latency REAL, created REAL)")
            self._conn.commit()

    @staticmethod
    def make_key(*parts) -> str:
        blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response, prompt_tokens, output_tokens, thinking_tokens, latency, model"
                " FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return {"response": row[0], "prompt_tokens": row[1] or 0, "output_tokens": row[2] or 0,
                "thinking_tokens": row[3] or 0, "latency": row[4] or 0.0, "model": row[5]}

    def put(self, key: str, *, model: str, tag: str, response: str, prompt_tokens: int,
            output_tokens: int, thinking_tokens: int, latency: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, model, tag, response, prompt_tokens, output_tokens, thinking_tokens,
                 latency, time.time()))
            self._conn.commit()

    def delete(self, key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache WHERE key = ?", (key,))
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
