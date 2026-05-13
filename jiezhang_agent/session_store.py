from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
else:
    BaseMessage = Any


def _utc_now_iso() -> str:
    """Return current UTC time in ISO format for consistent cross-timezone storage."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SessionIdentity:
    """
    Identity boundary for isolation.

    Why this exists:
    - tenant_id: organization/workspace boundary.
    - user_id: user boundary.
    - session_id: one conversation thread boundary.
    """

    tenant_id: str
    user_id: int
    session_id: str


class SessionStore:
    """
    SQLite-backed store for chat sessions + message history.

    We intentionally keep this layer simple and explicit so you can
    understand every SQL query before adopting advanced LangChain wrappers.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner
                    ON chat_sessions (tenant_id, user_id, updated_at);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages (session_id, id);

                CREATE INDEX IF NOT EXISTS idx_chat_messages_owner
                    ON chat_messages (tenant_id, user_id, session_id, id);
                """
            )

    def create_session(
        self,
        tenant_id: str,
        user_id: int,
        title: str | None = None,
        session_id: str | None = None,
    ) -> str:
        if user_id <= 0:
            raise ValueError("user_id must be a positive integer")
        sid = session_id or uuid.uuid4().hex
        now = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tenant_id, user_id FROM chat_sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            if row is not None:
                if row["tenant_id"] != tenant_id or int(row["user_id"]) != user_id:
                    raise PermissionError("session_id belongs to another tenant/user")
                return sid

            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, tenant_id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, tenant_id, user_id, title, now, now),
            )
        return sid

    def assert_session_owner(self, identity: SessionIdentity) -> None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT tenant_id, user_id
                FROM chat_sessions
                WHERE session_id = ?
                """,
                (identity.session_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"session_id '{identity.session_id}' does not exist")
        if row["tenant_id"] != identity.tenant_id or int(row["user_id"]) != identity.user_id:
            raise PermissionError("session identity mismatch; cross-user access blocked")

    def append_message(
        self,
        identity: SessionIdentity,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.assert_session_owner(identity)
        now = _utc_now_iso()
        meta_json = json.dumps(meta, ensure_ascii=False, default=str) if meta else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages
                    (session_id, tenant_id, user_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    identity.session_id,
                    identity.tenant_id,
                    identity.user_id,
                    role,
                    content,
                    meta_json,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = ?
                WHERE session_id = ?
                """,
                (now, identity.session_id),
            )

    def list_recent_messages(self, identity: SessionIdentity, limit: int = 12) -> list[sqlite3.Row]:
        self.assert_session_owner(identity)
        safe_limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, meta_json
                FROM chat_messages
                WHERE session_id = ? AND tenant_id = ? AND user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (identity.session_id, identity.tenant_id, identity.user_id, safe_limit),
            ).fetchall()
        # Reverse so model reads oldest -> newest.
        return list(reversed(rows))

    def list_recent_langchain_messages(
        self,
        identity: SessionIdentity,
        limit: int = 12,
    ) -> list[BaseMessage]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        rows = self.list_recent_messages(identity, limit=limit)
        messages: list[BaseMessage] = []
        for row in rows:
            role = str(row["role"])
            content = str(row["content"])
            meta = {}
            meta_raw = row["meta_json"]
            if meta_raw:
                try:
                    meta = json.loads(meta_raw)
                except json.JSONDecodeError:
                    meta = {}

            if role == "system":
                messages.append(SystemMessage(content=content))
            elif role == "human":
                messages.append(HumanMessage(content=content))
            elif role == "ai":
                messages.append(AIMessage(content=content))
            elif role == "tool":
                tool_call_id = str(meta.get("tool_call_id", ""))
                messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))
            # Unknown roles are ignored intentionally to keep model input clean.
        return messages
