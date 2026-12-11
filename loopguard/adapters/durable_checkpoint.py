"""Durable SQLite checkpointer and atomic approval-session store for LangGraph."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from typing import Any, Iterator, Sequence


def parse_persisted_expiry(value: Any) -> tuple[bool, float | None]:
    """Parse an optional persisted timestamp, rejecting bool, non-finite, or non-positive values."""
    if value is None:
        return True, None
    if isinstance(value, bool):
        return False, None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return False, None
    return True, parsed


_SENSITIVE_AUDIT_KEYS = (
    "secret",
    "password",
    "operator_token",
    "approval_hmac_secret",
    "api_key",
    "authorization",
    "credential",
    "lease_token",
)


def redact_audit_payload(obj: Any) -> Any:
    """Recursively redact sensitive credential/secret fields before writing audit entries."""
    if isinstance(obj, dict):
        redacted: dict[str, Any] = {}
        for k, v in obj.items():
            key_low = str(k).lower()
            if any(s in key_low for s in _SENSITIVE_AUDIT_KEYS):
                redacted[str(k)] = "[REDACTED]"
            else:
                redacted[str(k)] = redact_audit_payload(v)
        return redacted
    if isinstance(obj, list):
        return [redact_audit_payload(item) for item in obj]
    return obj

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
    """SQLite-backed LangGraph checkpointer with atomic cross-process approval claiming."""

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
                    status TEXT NOT NULL,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    fencing_generation INTEGER NOT NULL DEFAULT 0,
                    session_json TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(lg_approval_sessions)").fetchall()
            }
            if "lease_token" not in existing_cols:
                conn.execute("ALTER TABLE lg_approval_sessions ADD COLUMN lease_token TEXT")
            if "lease_expires_at" not in existing_cols:
                conn.execute("ALTER TABLE lg_approval_sessions ADD COLUMN lease_expires_at REAL")
            if "fencing_generation" not in existing_cols:
                conn.execute(
                    "ALTER TABLE lg_approval_sessions ADD COLUMN fencing_generation INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_resource_fences (
                    fencing_scope TEXT PRIMARY KEY,
                    highest_generation INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_kill_switch (
                    scope TEXT PRIMARY KEY,
                    active INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    activated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    event_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, isolation_level=None, timeout=15.0)

    def _row_to_tuple(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        checkpoint_ns: str,
        row: tuple[Any, ...],
    ) -> CheckpointTuple:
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

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock:
            conn = self._connect()
            try:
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
                return self._row_to_tuple(conn, thread_id, checkpoint_ns, row)
            finally:
                conn.close()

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

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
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
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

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

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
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
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints ordered newest-first, supporting thread/ns, before, metadata filter, and limit."""
        clauses: list[str] = []
        params: list[Any] = []

        if config is not None and "configurable" in config:
            conf = config["configurable"]
            if "thread_id" in conf:
                clauses.append("thread_id = ?")
                params.append(conf["thread_id"])
            if "checkpoint_ns" in conf:
                clauses.append("checkpoint_ns = ?")
                params.append(conf["checkpoint_ns"])

        if before is not None and "configurable" in before:
            before_id = get_checkpoint_id(before)
            if before_id:
                clauses.append("checkpoint_id < ?")
                params.append(before_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
            f"FROM lg_checkpoints {where_sql} ORDER BY checkpoint_id DESC"
        )

        results: list[CheckpointTuple] = []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                for full_row in rows:
                    t_id, cp_ns = full_row[0], full_row[1]
                    tup = self._row_to_tuple(conn, t_id, cp_ns, full_row[2:])
                    if filter:
                        if not all(tup.metadata.get(k) == v for k, v in filter.items()):
                            continue
                    results.append(tup)
                    if limit is not None and len(results) >= limit:
                        break
            finally:
                conn.close()

        return iter(results)

    # Atomic cross-process approval session persistence with lease + fencing token
    def save_session(self, task_id: str, payload: dict[str, Any], status: str = "PENDING_APPROVAL") -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT status FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if existing is not None and existing[0] == "RESUMING":
                    conn.execute("ROLLBACK")
                    raise RuntimeError(f"Cannot overwrite active RESUMING session '{task_id}'")
                conn.execute(
                    "INSERT INTO lg_approval_sessions(task_id, status, lease_token, lease_expires_at, session_json) "
                    "VALUES(?, ?, NULL, NULL, ?) "
                    "ON CONFLICT(task_id) DO UPDATE SET status = excluded.status, lease_token = NULL, "
                    "lease_expires_at = NULL, session_json = excluded.session_json",
                    (task_id, status, json.dumps(payload)),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    @staticmethod
    def _validate_lease_seconds(lease_seconds: float) -> None:
        if (
            isinstance(lease_seconds, bool)
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
            or lease_seconds > 3600
        ):
            raise ValueError("lease_seconds must be a finite number in (0, 3600]")

    @staticmethod
    def canonical_resource_id(target_or_args: dict[str, Any] | str | None) -> str:
        """Canonical resource identifier shared by LoopGuard runtime fencing and downstream services."""
        if isinstance(target_or_args, str):
            stripped = target_or_args.strip()
            return stripped if stripped else "global"
        if isinstance(target_or_args, dict):
            for key in ("target_id", "target", "account_id", "record_id", "item_id", "resource_id"):
                val = target_or_args.get(key)
                if val is not None and str(val).strip() != "":
                    return str(val).strip()
        return "global"

    @classmethod
    def canonical_fencing_scope(cls, target_or_args: dict[str, Any] | str | None) -> str:
        """Canonical resource/ownership fencing scope (`resource:<id>` or `resource:global`)."""
        return f"resource:{cls.canonical_resource_id(target_or_args)}"

    @staticmethod
    def _resolve_fencing_scope(
        task_id: str, payload: dict[str, Any], explicit_scope: str | None = None
    ) -> str:
        """Resolve and validate canonical ownership domain even when target is absent (resource:global)."""
        has_target = bool(
            payload.get("approved_target") is not None and str(payload.get("approved_target")).strip() != ""
        )
        target_scope = (
            SQLiteCheckpointSaver.canonical_fencing_scope(str(payload["approved_target"]))
            if has_target
            else "resource:global"
        )
        candidate = explicit_scope if explicit_scope is not None else payload.get("fencing_scope")
        if candidate is not None:
            cand_str = str(candidate).strip()
            normalized = (
                cand_str
                if cand_str.startswith("resource:")
                else SQLiteCheckpointSaver.canonical_fencing_scope(cand_str)
            )
            if normalized != target_scope:
                raise ValueError(
                    f"Explicit fencing_scope '{candidate}' conflicts with canonical target scope '{target_scope}'"
                )
            return normalized
        return target_scope

    def allocate_fencing_generation(
        self,
        task_id: str,
        lease_token: str,
        target_or_args: dict[str, Any] | str | None = None,
        fencing_scope: str | None = None,
    ) -> int | None:
        """Atomically allocate a monotonic resource fencing generation ONLY under an active valid lease."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT status, lease_token, lease_expires_at, session_json "
                    "FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                status, cur_tok, cur_exp, sess_json = row
                cur_exp_ok, cur_exp_val = parse_persisted_expiry(cur_exp)
                if (
                    status != "RESUMING"
                    or cur_tok != lease_token
                    or not cur_exp_ok
                    or cur_exp_val is None
                    or cur_exp_val < now
                ):
                    conn.execute("ROLLBACK")
                    return None
                sess_payload = json.loads(sess_json)
                if target_or_args is not None and sess_payload.get("approved_target") is None:
                    derived = self.canonical_fencing_scope(target_or_args)
                    if fencing_scope is None and sess_payload.get("fencing_scope") is None:
                        eff_scope = derived
                    else:
                        eff_scope = self._resolve_fencing_scope(task_id, sess_payload, fencing_scope or derived)
                else:
                    eff_scope = self._resolve_fencing_scope(task_id, sess_payload, fencing_scope)
                conn.execute(
                    "INSERT INTO lg_resource_fences(fencing_scope, highest_generation) VALUES(?, 1) "
                    "ON CONFLICT(fencing_scope) DO UPDATE SET highest_generation = highest_generation + 1",
                    (eff_scope,),
                )
                new_gen = int(
                    conn.execute(
                        "SELECT highest_generation FROM lg_resource_fences WHERE fencing_scope = ?",
                        (eff_scope,),
                    ).fetchone()[0]
                )
                conn.execute(
                    "UPDATE lg_approval_sessions SET fencing_generation = ? WHERE task_id = ? AND lease_token = ?",
                    (new_gen, task_id, lease_token),
                )
                conn.execute("COMMIT")
                return new_gen
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_highest_fencing_generation(self, target_or_args: dict[str, Any] | str | None = None) -> int:
        """Return the highest allocated fencing generation for the canonical resource scope."""
        scope = self.canonical_fencing_scope(target_or_args)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT highest_generation FROM lg_resource_fences WHERE fencing_scope = ?",
                    (scope,),
                ).fetchone()
                return int(row[0]) if row is not None and row[0] is not None else 0
            finally:
                conn.close()

    def claim_session_for_resume(
        self,
        task_id: str,
        lease_seconds: float = 30.0,
        fencing_scope: str | None = None,
        allocate_fencing: bool = True,
        approval_ttl_override_expires_at: float | None = None,
        require_approval_expiry: bool = False,
    ) -> tuple[dict[str, Any], str, int] | None:
        """Atomically claim PENDING_APPROVAL (or expired RESUMING) and allocate fencing ONLY for valid approvals."""
        self._validate_lease_seconds(lease_seconds)
        now = time.time()
        lease_token = uuid.uuid4().hex
        expires_at = now + lease_seconds
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT status, lease_expires_at, fencing_generation, session_json "
                    "FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                status, cur_exp, cur_gen, sess_json = row
                cur_exp_ok, cur_exp_val = parse_persisted_expiry(cur_exp)
                can_claim = (status == "PENDING_APPROVAL") or (
                    status == "RESUMING" and cur_exp_ok and cur_exp_val is not None and cur_exp_val < now
                )
                if not can_claim:
                    conn.execute("ROLLBACK")
                    return None
                sess_payload = json.loads(sess_json)
                created_ok, created_exp_val = parse_persisted_expiry(sess_payload.get("approval_expires_at"))
                override_ok, override_exp_val = parse_persisted_expiry(approval_ttl_override_expires_at)
                mandatory_expiry = bool(require_approval_expiry or sess_payload.get("require_approval_expiry"))
                is_missing_mandatory_exp = mandatory_expiry and created_exp_val is None
                is_malformed_exp = (not created_ok) or (not override_ok)
                if created_exp_val is not None and override_exp_val is not None:
                    eff_exp: float | None = min(created_exp_val, override_exp_val)
                else:
                    eff_exp = created_exp_val if created_exp_val is not None else override_exp_val
                is_expired = eff_exp is not None and now > eff_exp

                if allocate_fencing and not is_expired and not is_malformed_exp and not is_missing_mandatory_exp:
                    eff_scope = self._resolve_fencing_scope(task_id, sess_payload, fencing_scope)
                    conn.execute(
                        "INSERT INTO lg_resource_fences(fencing_scope, highest_generation) VALUES(?, 1) "
                        "ON CONFLICT(fencing_scope) DO UPDATE SET highest_generation = highest_generation + 1",
                        (eff_scope,),
                    )
                    new_gen = int(
                        conn.execute(
                            "SELECT highest_generation FROM lg_resource_fences WHERE fencing_scope = ?",
                            (eff_scope,),
                        ).fetchone()[0]
                    )
                else:
                    new_gen = int(cur_gen or 0)

                cur = conn.execute(
                    "UPDATE lg_approval_sessions SET status = 'RESUMING', lease_token = ?, "
                    "lease_expires_at = ?, fencing_generation = ? "
                    "WHERE task_id = ? AND ((status = 'PENDING_APPROVAL') OR (status = 'RESUMING' AND lease_expires_at < ?))",
                    (lease_token, expires_at, new_gen, task_id, now),
                )
                if cur.rowcount == 0:
                    conn.execute("ROLLBACK")
                    return None
                conn.execute("COMMIT")
                return sess_payload, lease_token, new_gen
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def activate_kill_switch(
        self, reason: str, actor: str = "operator", scope: str = "global"
    ) -> dict[str, Any]:
        """Persist an operator kill switch independently of any agent or policy."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_kill_switch(scope, active, reason, actor, activated_at) "
                    "VALUES(?, 1, ?, ?, ?) "
                    "ON CONFLICT(scope) DO UPDATE SET active = 1, reason = excluded.reason, "
                    "actor = excluded.actor, activated_at = excluded.activated_at",
                    (scope, reason, actor, now),
                )
                conn.execute("COMMIT")
                return {"scope": scope, "active": True, "reason": reason, "actor": actor, "activated_at": now}
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def deactivate_kill_switch(self, scope: str = "global") -> None:
        """Clear an operator kill switch."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM lg_kill_switch WHERE scope = ?", (scope,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def get_kill_switch(self, scope: str = "global") -> dict[str, Any] | None:
        """Return active kill switch metadata for scope, or None."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT scope, active, reason, actor, activated_at FROM lg_kill_switch "
                    "WHERE scope = ? AND active = 1",
                    (scope,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "scope": row[0],
                    "active": bool(row[1]),
                    "reason": row[2],
                    "actor": row[3],
                    "activated_at": float(row[4]),
                }
            finally:
                conn.close()

    def get_fencing_generation(self, task_id: str) -> int | None:
        """Return the current monotonically increasing fencing generation for task_id."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT fencing_generation FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return int(row[0]) if row is not None and row[0] is not None else None
            finally:
                conn.close()

    def verify_lease(self, task_id: str, lease_token: str) -> bool:
        """Return True iff task_id is still RESUMING under lease_token and has valid unexpired lease_expires_at."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT status, lease_token, lease_expires_at FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    return False
                status, cur_tok, cur_exp = row
                cur_exp_ok, cur_exp_val = parse_persisted_expiry(cur_exp)
                return (
                    status == "RESUMING"
                    and cur_tok == lease_token
                    and cur_exp_ok
                    and cur_exp_val is not None
                    and cur_exp_val >= now
                )
            finally:
                conn.close()

    def renew_lease(self, task_id: str, lease_token: str, lease_seconds: float = 30.0) -> bool:
        """Extend an active lease_token iff persisted lease_expires_at is valid, finite, and unexpired."""
        self._validate_lease_seconds(lease_seconds)
        now = time.time()
        new_exp = now + lease_seconds
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT status, lease_token, lease_expires_at FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return False
                status, cur_tok, cur_exp = row
                cur_exp_ok, cur_exp_val = parse_persisted_expiry(cur_exp)
                if (
                    status != "RESUMING"
                    or cur_tok != lease_token
                    or not cur_exp_ok
                    or cur_exp_val is None
                    or cur_exp_val < now
                ):
                    conn.execute("ROLLBACK")
                    return False
                cur = conn.execute(
                    "UPDATE lg_approval_sessions SET lease_expires_at = ? "
                    "WHERE task_id = ? AND status = 'RESUMING' AND lease_token = ?",
                    (new_exp, task_id, lease_token),
                )
                changed = cur.rowcount > 0
                conn.execute("COMMIT")
                return changed
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def release_session_claim(self, task_id: str, lease_token: str | None = None) -> bool:
        """Restore PENDING_APPROVAL only if the caller holds the active fencing lease_token."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                if lease_token is not None:
                    cur = conn.execute(
                        "UPDATE lg_approval_sessions SET status = 'PENDING_APPROVAL', lease_token = NULL, lease_expires_at = NULL "
                        "WHERE task_id = ? AND status = 'RESUMING' AND lease_token = ?",
                        (task_id, lease_token),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE lg_approval_sessions SET status = 'PENDING_APPROVAL', lease_token = NULL, lease_expires_at = NULL "
                        "WHERE task_id = ? AND status = 'RESUMING'",
                        (task_id,),
                    )
                changed = cur.rowcount > 0
                conn.execute("COMMIT")
                return changed
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()

    def load_session(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT session_json FROM lg_approval_sessions WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return json.loads(row[0]) if row is not None else None
            finally:
                conn.close()

    def delete_session(self, task_id: str, lease_token: str | None = None) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                if lease_token is not None:
                    cur = conn.execute(
                        "DELETE FROM lg_approval_sessions WHERE task_id = ? AND lease_token = ?",
                        (task_id, lease_token),
                    )
                else:
                    cur = conn.execute("DELETE FROM lg_approval_sessions WHERE task_id = ?", (task_id,))
                changed = cur.rowcount > 0
                conn.execute("COMMIT")
                return changed
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def append_audit_event(self, task_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a redacted ordered audit event that survives session deletion and process restarts."""
        clean_event = redact_audit_payload(dict(event))
        ts = float(clean_event.setdefault("ts", time.time()))
        clean_event.setdefault("task_id", task_id)
        event_name = str(clean_event.get("event", "unknown"))
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO lg_audit_log(task_id, ts, event_name, payload_json) VALUES(?, ?, ?, ?)",
                    (task_id, ts, event_name, json.dumps(clean_event, default=str)),
                )
                conn.execute("COMMIT")
                return clean_event
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def get_audit_log(self, task_id: str) -> list[dict[str, Any]]:
        """Return ordered persisted audit events for task_id across restarts."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT payload_json FROM lg_audit_log WHERE task_id = ? ORDER BY seq ASC",
                    (task_id,),
                ).fetchall()
                return [json.loads(r[0]) for r in rows]
            finally:
                conn.close()
