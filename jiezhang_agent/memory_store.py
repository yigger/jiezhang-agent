from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """
    User-level long-term memory store.

    Design choice:
    - Scope is (tenant_id, user_id, memory_key)
    - This avoids cross-user mixing by construction.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    tenant_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    memory_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, user_id, memory_key)
                );

                CREATE INDEX IF NOT EXISTS idx_user_memories_owner
                    ON user_memories (tenant_id, user_id, updated_at);
                """
            )

    def upsert_memory(
        self,
        tenant_id: str,
        user_id: int,
        memory_key: str,
        value: Any,
        source: str = "manual",
        confidence: float = 1.0,
    ) -> None:
        if user_id <= 0:
            raise ValueError("user_id must be a positive integer")
        if not memory_key.strip():
            raise ValueError("memory_key cannot be empty")

        now = _utc_now_iso()
        payload = json.dumps(value, ensure_ascii=False, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_memories
                    (tenant_id, user_id, memory_key, value_json, source, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, user_id, memory_key)
                DO UPDATE SET
                    value_json = excluded.value_json,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, user_id, memory_key, payload, source, float(confidence), now),
            )

    def list_memories(self, tenant_id: str, user_id: int, limit: int = 20) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_key, value_json, source, confidence, updated_at
                FROM user_memories
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (tenant_id, user_id, safe_limit),
            ).fetchall()

        result: list[dict[str, Any]] = []
        for row in rows:
            value_raw = str(row["value_json"])
            try:
                value = json.loads(value_raw)
            except json.JSONDecodeError:
                value = value_raw
            result.append(
                {
                    "memory_key": str(row["memory_key"]),
                    "value": value,
                    "source": str(row["source"]),
                    "confidence": float(row["confidence"]),
                    "updated_at": str(row["updated_at"]),
                }
            )
        return result

    def render_memories_for_prompt(
        self,
        tenant_id: str,
        user_id: int,
        limit: int = 10,
        max_chars: int = 1200,
    ) -> str:
        """
        Render a compact text block for SystemMessage injection.
        """
        memories = self.list_memories(tenant_id, user_id, limit=limit)
        if not memories:
            return ""

        lines: list[str] = []
        for item in memories:
            lines.append(f"- {item['memory_key']}: {item['value']}")
        block = "\n".join(lines)
        return block[:max_chars]

