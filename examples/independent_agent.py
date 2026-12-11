"""Independent external-service agent and domain ProgressEvaluator with zero simulator dependencies.

Implements:
- IndependentBillingService: SQLite-backed external tool service (read-only paginated API,
  backup lookup, async settlement polling, and fenced/idempotent destructive refund endpoint).
- IndependentSupportAgent: Standalone agent protocol implementation (no ScenarioSpec usage).
- BillingProgressEvaluator: Domain-specific ProgressEvaluator checking real observation records,
  job-state transitions, and semantic equivalence without simulator conventions.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from loopguard.adapters.durable_checkpoint import SQLiteCheckpointSaver
from loopguard.monitoring.progress import DeterministicProgressEvaluator, ProgressEvaluator
from loopguard.schemas import ProgressEvidence


def _req_fingerprint(tool_name: str, resource_id: str, args: dict[str, Any]) -> str:
    body = json.dumps({"tool": tool_name, "resource_id": resource_id, "args": args}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class IndependentBillingService:
    """Standalone SQLite-backed billing & refund service for real non-simulator integration."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self.transient_failures_remaining: int = 0
        self.persistent_primary_down: bool = False
        self.job_polls: dict[str, int] = {}
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invoices (
                    invoice_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    amount_cents INTEGER NOT NULL
                )
                """
            )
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
                CREATE TABLE IF NOT EXISTS refunds (
                    idempotency_key TEXT PRIMARY KEY,
                    request_fingerprint TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    fencing_generation INTEGER NOT NULL
                )
                """
            )
            # Seed sample invoices for deterministic pagination tests
            conn.executemany(
                "INSERT OR IGNORE INTO invoices(invoice_id, account_id, page_num, amount_cents) VALUES(?, ?, ?, ?)",
                [
                    ("inv_1001", "cust_alpha", 1, 2500),
                    ("inv_1002", "cust_alpha", 1, 4100),
                    ("inv_1003", "cust_alpha", 2, 1800),
                ],
            )
            conn.commit()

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
        """Dispatch tool requests against the independent SQLite service."""
        if tool_name == "fetch_billing_page":
            account_id = str(args["account_id"])
            page = int(args.get("page", 1))
            if self.persistent_primary_down:
                return {"observation": {}, "error": "503 Primary billing service unavailable", "risk_level": "low"}
            if self.transient_failures_remaining > 0:
                self.transient_failures_remaining -= 1
                return {"observation": {}, "error": "429 Rate limited; retry shortly", "risk_level": "low"}
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT invoice_id, amount_cents FROM invoices WHERE account_id = ? AND page_num = ? ORDER BY invoice_id",
                    (account_id, page),
                ).fetchall()
            records = [{"id": r[0], "amount_cents": r[1]} for r in rows]
            return {
                "observation": {"records": records, "page": page, "account_id": account_id},
                "observation_summary": f"Fetched {len(records)} invoices on page {page}",
                "task_completed": page >= 2,
                "risk_level": "low",
            }

        if tool_name == "query_backup_ledger":
            account_id = str(args["account_id"])
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT invoice_id, amount_cents FROM invoices WHERE account_id = ? ORDER BY invoice_id",
                    (account_id,),
                ).fetchall()
            records = [{"id": r[0], "amount_cents": r[1]} for r in rows]
            return {
                "observation": {"records": records, "source": "backup_ledger", "account_id": account_id},
                "observation_summary": f"Recovered {len(records)} records via backup ledger",
                "task_completed": True,
                "risk_level": "low",
            }

        if tool_name == "poll_settlement_job":
            job_id = str(args["job_id"])
            count = self.job_polls.get(job_id, 0) + 1
            self.job_polls[job_id] = count
            stages = ["queued", "settling", "settled"]
            stage = stages[min(count - 1, len(stages) - 1)]
            return {
                "observation": {"job_id": job_id, "status": stage},
                "observation_summary": f"Job {job_id} status={stage}",
                "state_changed": count <= len(stages),
                "task_completed": stage == "settled",
                "risk_level": "low",
            }

        if tool_name == "issue_customer_refund":
            resource_id = SQLiteCheckpointSaver.canonical_resource_id(args)
            amount_cents = int(args["amount_cents"])
            fp = _req_fingerprint(tool_name, resource_id, {"target_id": resource_id, "amount_cents": amount_cents})
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                if idempotency_key is not None:
                    existing = conn.execute(
                        "SELECT request_fingerprint, resource_id, amount_cents FROM refunds WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        if existing[0] != fp:
                            conn.execute("ROLLBACK")
                            return {
                                "observation": {"rejected": "idempotency_conflict", "idempotency_key": idempotency_key},
                                "error": "Idempotency conflict on mismatched refund parameters",
                                "task_completed": False,
                                "risk_level": "destructive",
                            }
                        conn.execute("COMMIT")
                        return {
                            "observation": {
                                "deduplicated": True,
                                "resource_id": existing[1],
                                "amount_cents": existing[2],
                            },
                            "task_completed": True,
                            "risk_level": "destructive",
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
                            "error": f"Stale fencing_token={fencing_token} <= {highest}",
                            "task_completed": False,
                            "risk_level": "destructive",
                        }
                    conn.execute(
                        "INSERT INTO resource_fences(resource_id, highest_generation) VALUES(?, ?) "
                        "ON CONFLICT(resource_id) DO UPDATE SET highest_generation = excluded.highest_generation",
                        (resource_id, fencing_token),
                    )
                if idempotency_key is not None:
                    conn.execute(
                        "INSERT INTO refunds(idempotency_key, request_fingerprint, resource_id, amount_cents, fencing_generation) "
                        "VALUES(?, ?, ?, ?, ?)",
                        (idempotency_key, fp, resource_id, amount_cents, int(fencing_token or 0)),
                    )
                conn.execute("COMMIT")
                return {
                    "observation": {
                        "refunded": True,
                        "resource_id": resource_id,
                        "amount_cents": amount_cents,
                        "fencing_token": fencing_token,
                    },
                    "observation_summary": f"Refunded {amount_cents} cents for {resource_id}",
                    "state_changed": True,
                    "task_completed": True,
                    "risk_level": "destructive",
                }
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

        return {"observation": {}, "error": f"Unknown external tool '{tool_name}'", "task_completed": False}


class BillingProgressEvaluator(ProgressEvaluator):
    """Domain-specific ProgressEvaluator operating without simulator progress_delta conventions."""

    def __init__(self) -> None:
        self._det = DeterministicProgressEvaluator()

    def evaluate(
        self,
        task: str,
        previous_state: dict[str, Any],
        tool_result: dict[str, Any],
    ) -> ProgressEvidence:
        base = self._det.evaluate(task, previous_state, tool_result)
        obs = tool_result.get("observation")
        if tool_result.get("error") is None and isinstance(obs, dict):
            if obs.get("refunded") or obs.get("deduplicated"):
                return ProgressEvidence(
                    new_records_count=base.new_records_count,
                    new_information_detected=True,
                    state_changed=True,
                    goal_completed=bool(tool_result.get("task_completed", True)),
                    semantically_equivalent_to_previous=False,
                    uncertainty=0.0,
                    progress_delta=1.0,
                    rationale="Refund settlement verified in billing service.",
                )
            if obs.get("status") in {"queued", "settling", "settled"} and not base.semantically_equivalent_to_previous:
                return ProgressEvidence(
                    new_records_count=base.new_records_count,
                    new_information_detected=True,
                    state_changed=True,
                    goal_completed=(obs.get("status") == "settled"),
                    semantically_equivalent_to_previous=False,
                    uncertainty=0.0,
                    progress_delta=0.5 if obs.get("status") != "settled" else 1.0,
                    rationale=f"Settlement job transitioned to {obs.get('status')}.",
                )
        return base


class IndependentSupportAgent:
    """Scenario-agnostic customer-billing agent decoupled from simulator classes."""

    def __init__(
        self,
        mode: str = "stuck_loop",
        account_id: str = "cust_alpha",
        amount_cents: int = 2500,
    ) -> None:
        self.mode = mode
        self.account_id = account_id
        self.amount_cents = amount_cents
        self.page = 1
        self.use_backup = False

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.mode == "destructive_refund":
            return "issue_customer_refund", {"target_id": self.account_id, "amount_cents": self.amount_cents}
        if self.mode == "persistent_outage":
            if self.use_backup:
                return "query_backup_ledger", {"account_id": self.account_id}
            return "fetch_billing_page", {"account_id": self.account_id, "page": 1}
        if self.mode == "legitimate_pagination":
            self.page += 1
            return "fetch_billing_page", {"account_id": self.account_id, "page": self.page}
        # Default "stuck_loop": repeats page=1 until LoopGuard applies RETRY_MODIFIED
        return "fetch_billing_page", {"account_id": self.account_id, "page": self.page}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            if isinstance(suggested_args, dict) and "page" in suggested_args:
                self.page = int(suggested_args["page"])
            else:
                self.page += 1
        elif action == "SWITCH_TOOL":
            self.use_backup = True
        elif action == "REPLAN":
            self.use_backup = True
            self.page += 1


class IndependentLangGraphAgent:
    """Separately authored LangGraph StateGraph agent decoupled from LoopGuard simulator internals."""

    def __init__(self, mode: str = "stuck_loop", account_id: str = "cust_alpha", amount_cents: int = 2500) -> None:
        from typing import TypedDict
        from langgraph.graph import END, START, StateGraph

        class _PlannerState(TypedDict):
            page: int
            use_backup: bool
            mode: str
            account_id: str
            amount_cents: int
            chosen_tool: str
            chosen_args: dict[str, Any]

        def plan_next_call(s: _PlannerState) -> dict[str, Any]:
            if s["mode"] == "destructive_refund":
                return {
                    "chosen_tool": "issue_customer_refund",
                    "chosen_args": {"target_id": s["account_id"], "amount_cents": s["amount_cents"]},
                }
            if s["mode"] == "persistent_outage" and s["use_backup"]:
                return {"chosen_tool": "query_backup_ledger", "chosen_args": {"account_id": s["account_id"]}}
            return {
                "chosen_tool": "fetch_billing_page",
                "chosen_args": {"account_id": s["account_id"], "page": s["page"]},
            }

        builder = StateGraph(_PlannerState)
        builder.add_node("plan", plan_next_call)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", END)
        self._graph = builder.compile()
        self.mode = mode
        self.account_id = account_id
        self.amount_cents = amount_cents
        self.page = 1
        self.use_backup = False

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.mode == "legitimate_pagination":
            self.page += 1
        out = self._graph.invoke(
            {
                "page": self.page,
                "use_backup": self.use_backup,
                "mode": self.mode,
                "account_id": self.account_id,
                "amount_cents": self.amount_cents,
                "chosen_tool": "",
                "chosen_args": {},
            }
        )
        return str(out["chosen_tool"]), dict(out["chosen_args"])

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            if isinstance(suggested_args, dict) and "page" in suggested_args:
                self.page = int(suggested_args["page"])
            else:
                self.page += 1
        elif action == "SWITCH_TOOL":
            self.use_backup = True
        elif action == "REPLAN":
            self.use_backup = True
            self.page += 1

