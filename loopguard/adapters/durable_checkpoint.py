"""Lightweight durable SQLite checkpointer and approval session store for LangGraph."""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any, Iterator, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)


class SQLiteCheckpointSaver(BaseCheckpointSaver):
    """SQLite-backed LangGraph checkpointer using BaseCheckpointSaver.serde."""

    def __init__(self, db_path: str) -> None:
        super().__init__()
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_approval_sessions (
                    task_id TEXT PRIMARY KEY,
                    session_json TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15.0)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock, self._connect() as conn:
            if checkpoint_id:
                row = conn.execute(
                    "SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
                    "FROM lg_checkpoints WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=?",
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
                    "FROM lg_checkpoints WHERE thread_id=? AND checkpoint_ns=? "
                    "ORDER BY checkpoint_id DESC LIMIT 1",
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if row is None:
                return None

            cp_id, parent_id, cp_type, cp_blob, meta_blob = row
            writes_rows = conn.execute(
                "SELECT task_id, channel, type, value FROM lg_writes "
                "WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=? ORDER BY idx ASC",
                (thread_id, checkpoint_ns, cp_id),
            ).fetchall()

        checkpoint = self.serde.loads_typed((cp_type, cp_blob))
        metadata = json.loads(meta_blob.decode("utf-8"))
        pending_writes = [
            (t_id, ch, self.serde.loads_typed((v_type, v_blob)))
            for t_id, ch, v_type, v_blob in writes_rows
        ]
        cp_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": cp_id,
            }
        }
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config=cp_config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = config["configurable"].get("checkpoint_id")
        cp_id = checkpoint["id"]
        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        meta_blob = json.dumps(metadata, default=str).encode("utf-8")

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lg_checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                    type=excluded.type,
                    checkpoint=excluded.checkpoint,
                    metadata=excluded.metadata
                """,
                (thread_id, checkpoint_ns, cp_id, parent_id, cp_type, cp_blob, meta_blob),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": cp_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        cp_id = config["configurable"]["checkpoint_id"]

        with self._lock, self._connect() as conn:
            for idx, (channel, value) in enumerate(writes):
                v_type, v_blob = self.serde.dumps_typed(value)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO lg_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, checkpoint_ns, cp_id, task_id, idx, channel, v_type, v_blob),
                )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            return iter([])
        tup = self.get_tuple(config)
        return iter([tup] if tup is not None else [])

    # Approval session persistence helpers
    def save_session(self, task_id: str, payload: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO lg_approval_sessions(task_id, session_json) VALUES(?, ?) "
                "ON CONFLICT(task_id) DO UPDATE SET session_json = excluded.session_json",
                (task_id, json.dumps(payload)),
            )

    def load_session(self, task_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT session_json FROM lg_approval_sessions WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            return json.loads(row[0]) if row is not None else None

    def delete_session(self, task_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM lg_approval_sessions WHERE task_id = ?", (task_id,))
