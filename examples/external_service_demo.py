"""Realistic external SQLite-backed downstream service integration demo for LoopGuard."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.policy.rule_policy import RuleBasedPolicy


class DownstreamLedgerService:
    """SQLite-backed downstream service enforcing atomic fencing generations and idempotency keys."""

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
        resource_id = str(args.get("target_id") or args.get("record_id") or "global")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT action, fencing_generation FROM executed_ops WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    conn.execute("COMMIT")
                    return {
                        "observation": {"deduplicated": True, "action": existing[0]},
                        "progress_delta": 1.0,
                        "task_completed": True,
                    }

            if fencing_token is not None:
                row = conn.execute(
                    "SELECT highest_generation FROM resource_fences WHERE resource_id = ?",
                    (resource_id,),
                ).fetchone()
                highest = int(row[0]) if row is not None else 0
                if fencing_token < highest:
                    conn.execute("ROLLBACK")
                    return {
                        "observation": {"rejected": "stale_fencing_generation"},
                        "error": f"Stale fencing_token={fencing_token} < {highest}",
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
                    "INSERT INTO executed_ops(idempotency_key, resource_id, action, fencing_generation) "
                    "VALUES(?, ?, ?, ?)",
                    (idempotency_key, resource_id, tool_name, int(fencing_token or 0)),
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
