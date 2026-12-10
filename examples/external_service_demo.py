"""Realistic external SQLite-backed downstream service integration demo for LoopGuard."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.policy.rule_policy import RuleBasedPolicy


def _canonical_resource_id(args: dict[str, Any]) -> str:
    for key in ("target_id", "target", "account_id", "record_id", "item_id", "resource_id"):
        val = args.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return "global"


def _canonical_request_fingerprint(tool_name: str, resource_id: str, args: dict[str, Any]) -> str:
    payload = json.dumps(
        {"tool": tool_name, "resource_id": resource_id, "args": args},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DownstreamLedgerService:
    """SQLite-backed downstream service enforcing resource-scoped fencing & request-bound idempotency."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS resource_fences (
                    resource_id TEXT PRIMARY KEY,
                    highest_generation INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executed_ops (
                    idempotency_key TEXT PRIMARY KEY,
                    request_fingerprint TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    fencing_generation INTEGER NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, isolation_level=None, timeout=15.0)

    def execute(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        fencing_token: int | None = None,
    ) -> dict[str, Any]:
        resource_id = _canonical_resource_id(args)
        req_fp = _canonical_request_fingerprint(tool_name, resource_id, args)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT request_fingerprint, resource_id, action, fencing_generation "
                    "FROM executed_ops WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    existing_fp, existing_res, existing_action, _ = existing
                    if existing_fp != req_fp or existing_res != resource_id or existing_action != tool_name:
                        conn.execute("ROLLBACK")
                        return {
                            "observation": {
                                "rejected": "idempotency_conflict",
                                "idempotency_key": idempotency_key,
                            },
                            "error": (
                                f"Idempotency conflict: key '{idempotency_key}' was reused with "
                                f"different tool/resource/arguments"
                            ),
                            "progress_delta": 0.0,
                            "task_completed": False,
                        }
                    conn.execute("COMMIT")
                    return {
                        "observation": {
                            "deduplicated": True,
                            "resource_id": existing_res,
                            "action": existing_action,
                        },
                        "progress_delta": 1.0,
                        "task_completed": True,
                    }

            if fencing_token is not None:
                row = conn.execute(
                    "SELECT highest_generation FROM resource_fences WHERE resource_id = ?",
                    (resource_id,),
                ).fetchone()
                highest = int(row[0]) if row is not None else 0
                if fencing_token <= highest:
                    conn.execute("ROLLBACK")
                    return {
                        "observation": {"rejected": "stale_fencing_generation"},
                        "error": f"Stale fencing_token={fencing_token} <= {highest} for resource '{resource_id}'",
                        "progress_delta": 0.0,
                        "task_completed": False,
                    }
                conn.execute(
                    "INSERT INTO resource_fences(resource_id, highest_generation) VALUES(?, ?) "
                    "ON CONFLICT(resource_id) DO UPDATE SET highest_generation = excluded.highest_generation",
                    (resource_id, fencing_token),
                )

            if idempotency_key is not None:
                conn.execute(
                    "INSERT INTO executed_ops(idempotency_key, request_fingerprint, resource_id, action, fencing_generation) "
                    "VALUES(?, ?, ?, ?, ?)",
                    (idempotency_key, req_fp, resource_id, tool_name, int(fencing_token or 0)),
                )
            conn.execute("COMMIT")
            return {
                "observation": {"committed": True, "resource_id": resource_id, "fencing_token": fencing_token},
                "progress_delta": 1.0,
                "task_completed": True,
                "state_changed": True,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()


class _DemoAgent:
    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "execute_sensitive_action", {"target_id": "ledger_acc_9"}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        pass


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runtime_db = Path(tmp) / "runtime.db"
        ledger_db = Path(tmp) / "downstream_ledger.db"
        service = DownstreamLedgerService(ledger_db)

        runner = LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            approved_tools={"execute_sensitive_action"},
            tool_arg_schemas={"execute_sensitive_action": {"required": ["target_id"], "allowed_keys": ["target_id"]}},
            authorized_operators={"alice_admin"},
            operator_token_verifier=lambda actor, tok: actor == "alice_admin" and tok == "demo-secret",
            production_mode=True,
            use_human_interrupt=True,
            approval_ttl_seconds=120.0,
            durable_db_path=str(runtime_db),
        )

        paused = runner.run(
            task_id="ext_demo_1",
            task="Purge ledger_acc_9",
            agent=_DemoAgent(),
            tool_executor=service.execute,
            initial_tool="execute_sensitive_action",
            initial_args={"target_id": "ledger_acc_9"},
            available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
            max_budget=4,
        )
        print("Step 1 (Pause for approval):", paused.approval_status)

        resumed = runner.resume(
            "ext_demo_1",
            approved=True,
            actor="alice_admin",
            operator_token="demo-secret",
        )
        print("Step 2 (Resumed & committed):", resumed.trajectory.completed, resumed.trajectory.events[-1].observation)


if __name__ == "__main__":
    main()
