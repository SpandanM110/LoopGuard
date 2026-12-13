"""Adversarial tests for distributed approval, restart trajectory restoration, idempotency, and pagination."""

import multiprocessing
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from loopguard.adapters.durable_checkpoint import SQLiteCheckpointSaver, redact_audit_payload
from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.controller.recovery import SafetyController, SQLiteIdempotencyStore
from loopguard.policy.rule_policy import RuleBasedPolicy


def test_two_runner_approval_race_allows_only_one_resume(tmp_path: Path) -> None:
    db_file = str(tmp_path / "race_hitl.db")
    exec_calls: list[int] = []

    class _Agent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_race"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(1)
        return {"observation": {"done": True}, "progress_delta": 1.0, "task_completed": True, "risk_level": "destructive"}

    runner_origin = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner_origin.run(
        task_id="race_task_1",
        task="Purge acc_race",
        agent=_Agent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_race"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(exec_calls) == 0

    # Two independent runner instances (simulating two processes) race to resume
    r_a = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    r_b = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )

    def _try_resume(r: LoopGuardLangGraphRunner) -> str:
        try:
            res = r.resume("race_task_1", approved=True, agent=_Agent(), tool_executor=executor)
            return res.approval_status
        except (RuntimeError, KeyError):
            return "REJECTED_CONCURRENT_CLAIM"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_try_resume, [r_a, r_b]))

    assert outcomes.count("APPROVED") == 1
    assert outcomes.count("REJECTED_CONCURRENT_CLAIM") == 1
    assert len(exec_calls) == 1


def test_restart_trajectory_and_metrics_restoration(tmp_path: Path) -> None:
    db_file = str(tmp_path / "restart_traj.db")

    class _TwoStepAgent:
        def __init__(self) -> None:
            self.step = 0

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            self.step += 1
            if self.step == 1 and len(state.get("trajectory", [])) == 0:
                return "query_records", {"status": "active", "page": 1}
            return "execute_sensitive_action", {"target_id": "acc_99"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "query_records":
            return {"observation": {"records": [{"id": "r1"}]}, "progress_delta": 1.0, "task_completed": False}
        return {"observation": {"purged": True}, "progress_delta": 1.0, "task_completed": True, "risk_level": "destructive"}

    r1 = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records", "execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = r1.run(
        task_id="traj_restore_1",
        task="Read then purge acc_99",
        agent=_TwoStepAgent(),
        tool_executor=executor,
        initial_tool="query_records",
        initial_args={"status": "active", "page": 1},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=6,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(paused.trajectory.events) == 1

    # Reconstruct on a brand-new runner and resume
    r2 = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records", "execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    resumed = r2.resume("traj_restore_1", approved=True, agent=_TwoStepAgent(), tool_executor=executor)
    assert resumed.trajectory.completed is True
    assert len(resumed.trajectory.events) == 2
    assert resumed.trajectory.events[0].tool_name == "query_records"
    assert resumed.trajectory.events[1].tool_name == "execute_sensitive_action"


def test_external_idempotency_key_propagated_and_stable_on_retry(tmp_path: Path) -> None:
    seen_keys: list[str] = []

    class _RetryAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "unstable_api", {"request_id": "req_idem_1"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def idem_executor(tool_name: str, args: dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
        assert idempotency_key is not None
        seen_keys.append(idempotency_key)
        if len(seen_keys) == 1:
            return {"observation": None, "error": "HTTP 503", "progress_delta": 0.0, "task_completed": False}
        return {"observation": {"ok": True}, "error": None, "progress_delta": 1.0, "task_completed": True}

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"unstable_api"},
        use_human_interrupt=False,
        durable_db_path=str(tmp_path / "idem_prop.db"),
    )
    res = runner.run(
        task_id="idem_prop_1",
        task="Call unstable API with idempotency key",
        agent=_RetryAgent(),
        tool_executor=idem_executor,
        initial_tool="unstable_api",
        initial_args={"request_id": "req_idem_1"},
        available_actions=["CONTINUE", "RETRY_MODIFIED", "STOP"],
        max_budget=5,
    )
    assert res.trajectory.completed is True
    assert len(seen_keys) == 2
    assert seen_keys[0] == seen_keys[1]
    assert seen_keys[0].startswith("lg_")


def test_stale_completion_cannot_overwrite_reconciled_state(tmp_path: Path) -> None:
    store = SQLiteIdempotencyStore(tmp_path / "stale.db")
    fp = SafetyController._call_fingerprint("charge_api", {"id": "1"})

    assert store.reserve(fp) is True
    assert store.complete(fp, succeeded=False, uncertain=True) is True
    assert store.get_state(fp) == "IN_DOUBT"

    # Operator reconciles as FAILED
    assert store.reconcile(fp, succeeded=False) is True
    assert store.get_state(fp) == "FAILED"

    # Delayed stale worker attempts to mark SUCCEEDED -> must be rejected!
    assert store.complete(fp, succeeded=True) is False
    assert store.get_state(fp) == "FAILED"


def test_crash_after_external_execution_blocks_duplicate_until_reconciled(tmp_path: Path) -> None:
    external_charges: list[str] = []

    class _PayAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_api", {"order": "ord_crash"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def crashing_executor(tool_name: str, args: dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
        external_charges.append(idempotency_key or "no_key")
        raise ConnectionError("Connection dropped after external charge")

    db_file = str(tmp_path / "crash_ext.db")
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"charge_api"},
        tool_risk_levels={"charge_api": "medium"},
        use_human_interrupt=False,
        durable_db_path=db_file,
    )
    r1 = runner.run(
        task_id="crash_1",
        task="Charge ord_crash",
        agent=_PayAgent(),
        tool_executor=crashing_executor,
        initial_tool="charge_api",
        initial_args={"order": "ord_crash"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=3,
    )
    assert len(external_charges) == 1
    assert "uncertain_execution_in_doubt" in (r1.trajectory.termination_reason or "")

    # Second run must NOT re-charge while IN_DOUBT
    r2 = runner.run(
        task_id="crash_2",
        task="Retry ord_crash",
        agent=_PayAgent(),
        tool_executor=crashing_executor,
        initial_tool="charge_api",
        initial_args={"order": "ord_crash"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=3,
    )
    assert len(external_charges) == 1
    assert r2.trajectory.termination_reason == "blocked_duplicate_side_effect"

    # Reconcile as SUCCEEDED externally -> still permanently blocked from duplicate charge!
    fp = SafetyController._call_fingerprint("charge_api", {"order": "ord_crash"})
    runner.idempotency_store.reconcile(fp, succeeded=True)
    r3 = runner.run(
        task_id="crash_3",
        task="After reconciled success",
        agent=_PayAgent(),
        tool_executor=crashing_executor,
        initial_tool="charge_api",
        initial_args={"order": "ord_crash"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=3,
    )
    assert len(external_charges) == 1
    assert r3.trajectory.termination_reason == "blocked_duplicate_side_effect"


def test_sqlite_checkpoint_list_supports_before_filter_and_limit(tmp_path: Path) -> None:
    saver = SQLiteCheckpointSaver(str(tmp_path / "cp_list.db"))
    for idx, step_tag in enumerate(["a", "b", "a"], start=1):
        cp = {"v": 1, "id": f"cp_{idx:03d}", "ts": "2026-12-10T00:00:00Z", "channel_values": {}, "channel_versions": {}, "versions_seen": {}, "pending_sends": []}
        saver.put(
            {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}},
            cp,  # type: ignore[arg-type]
            {"source": "loop", "step": idx, "tag": step_tag},  # type: ignore[arg-type]
            {},
        )

    all_cps = list(saver.list({"configurable": {"thread_id": "t1"}}))
    assert [c.checkpoint["id"] for c in all_cps] == ["cp_003", "cp_002", "cp_001"]

    limited = list(saver.list({"configurable": {"thread_id": "t1"}}, limit=2))
    assert [c.checkpoint["id"] for c in limited] == ["cp_003", "cp_002"]

    before_cp3 = list(saver.list({"configurable": {"thread_id": "t1"}}, before={"configurable": {"thread_id": "t1", "checkpoint_id": "cp_003"}}))
    assert [c.checkpoint["id"] for c in before_cp3] == ["cp_002", "cp_001"]

    filtered = list(saver.list({"configurable": {"thread_id": "t1"}}, filter={"tag": "a"}))
    assert [c.checkpoint["id"] for c in filtered] == ["cp_003", "cp_001"]


def test_consumed_approval_allows_subsequent_ordinary_tool_execution(tmp_path: Path) -> None:
    executed: list[str] = []

    class _DestructiveThenReadAgent:
        def __init__(self) -> None:
            self.step = 0

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            self.step += 1
            if len(state.get("trajectory", [])) == 0:
                return "execute_sensitive_action", {"target_id": "acc_ab"}
            return "query_records", {"status": "active", "page": 1}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        executed.append(tool_name)
        if tool_name == "execute_sensitive_action":
            return {"observation": {"purged": True}, "progress_delta": 1.0, "task_completed": False, "risk_level": "destructive"}
        return {"observation": {"records": [{"id": "r1"}]}, "progress_delta": 1.0, "task_completed": True}

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action", "query_records"},
        use_human_interrupt=True,
        durable_db_path=str(tmp_path / "consume.db"),
    )
    paused = runner.run(
        task_id="consume_1",
        task="Purge acc_ab then query records",
        agent=_DestructiveThenReadAgent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_ab"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert executed == []

    resumed = runner.resume("consume_1", approved=True)
    assert resumed.trajectory.completed is True
    assert executed == ["execute_sensitive_action", "query_records"]


def test_abandoned_resuming_lease_expires_and_fences_stale_worker(tmp_path: Path) -> None:
    saver = SQLiteCheckpointSaver(str(tmp_path / "lease.db"))
    saver.save_session("lease_task_1", {"task_id": "lease_task_1"}, status="PENDING_APPROVAL")

    claim1 = saver.claim_session_for_resume("lease_task_1", lease_seconds=0.2)
    assert claim1 is not None
    _, token1, gen1 = claim1
    assert gen1 == 1

    # While lease is active, a second worker cannot claim
    assert saver.claim_session_for_resume("lease_task_1", lease_seconds=30.0) is None

    # After lease expires, worker 2 reclaims safely with a new fencing token
    time.sleep(0.25)
    claim2 = saver.claim_session_for_resume("lease_task_1", lease_seconds=30.0)
    assert claim2 is not None
    _, token2, gen2 = claim2
    assert token2 != token1
    assert gen2 == 2

    # Stale worker 1's fenced release/delete cannot touch worker 2's active claim
    assert saver.release_session_claim("lease_task_1", lease_token=token1) is False
    assert saver.delete_session("lease_task_1", lease_token=token1) is False
    assert saver.delete_session("lease_task_1", lease_token=token2) is True


def _mp_reserve_worker(args: tuple[str, str]) -> bool:
    db_path, fp = args
    return SQLiteIdempotencyStore(db_path).reserve(fp)


def _mp_claim_worker(args: tuple[str, str]) -> bool:
    db_path, task_id = args
    return SQLiteCheckpointSaver(db_path).claim_session_for_resume(task_id) is not None


def test_real_multiprocessing_cross_process_sqlite_locking(tmp_path: Path) -> None:
    db_file = str(tmp_path / "mp_shared.db")
    SQLiteIdempotencyStore(db_file)
    saver = SQLiteCheckpointSaver(db_file)
    saver.save_session("mp_task_1", {"task_id": "mp_task_1"}, status="PENDING_APPROVAL")

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        idem_results = pool.map(_mp_reserve_worker, [(db_file, "mp_fp_1"), (db_file, "mp_fp_1")])
        claim_results = pool.map(_mp_claim_worker, [(db_file, "mp_task_1"), (db_file, "mp_task_1")])

    assert sum(1 for ok in idem_results if ok) == 1
    assert sum(1 for ok in claim_results if ok) == 1


def test_sqlite_schema_migration_upgrades_legacy_approval_table(tmp_path: Path) -> None:
    db_file = str(tmp_path / "legacy_schema.db")
    conn = sqlite3.connect(db_file)
    try:
        conn.execute(
            """
            CREATE TABLE lg_approval_sessions (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                session_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO lg_approval_sessions (task_id, status, session_json) VALUES (?, ?, ?)",
            ("legacy_task_1", "PENDING_APPROVAL", '{"task_id": "legacy_task_1", "task": "Legacy job"}'),
        )
        conn.commit()
    finally:
        conn.close()

    saver = SQLiteCheckpointSaver(db_file)
    claimed = saver.claim_session_for_resume("legacy_task_1", lease_seconds=10.0)
    assert claimed is not None
    payload, lease_token, gen = claimed
    assert payload["task_id"] == "legacy_task_1"
    assert gen == 1
    assert saver.verify_lease("legacy_task_1", lease_token)

    with pytest.raises(RuntimeError, match="RESUMING"):
        saver.save_session("legacy_task_1", {"task_id": "legacy_task_1"}, status="PENDING_APPROVAL")


def test_lease_seconds_validation_and_renewal(tmp_path: Path) -> None:
    db_file = str(tmp_path / "lease_val.db")
    saver = SQLiteCheckpointSaver(db_file)
    saver.save_session("lease_task", {"task_id": "lease_task"}, status="PENDING_APPROVAL")

    with pytest.raises(ValueError):
        saver.claim_session_for_resume("lease_task", lease_seconds=0.0)
    with pytest.raises(ValueError):
        saver.claim_session_for_resume("lease_task", lease_seconds=-5.0)
    with pytest.raises(ValueError):
        saver.claim_session_for_resume("lease_task", lease_seconds=9999.0)

    claimed = saver.claim_session_for_resume("lease_task", lease_seconds=0.15)
    assert claimed is not None
    _, token, gen = claimed
    assert gen == 1
    assert saver.renew_lease("lease_task", token, lease_seconds=5.0)
    time.sleep(0.2)
    assert saver.verify_lease("lease_task", token)
    assert not saver.renew_lease("lease_task", "wrong_token", lease_seconds=5.0)


def test_stale_worker_blocked_at_execution_boundary_after_lease_expiry(tmp_path: Path) -> None:
    db_file = str(tmp_path / "stale_worker.db")
    exec_calls: list[str] = []

    class _SlowResumeAgent:
        def __init__(
            self,
            entered_event: Any = None,
            release_event: Any = None,
        ) -> None:
            self.entered_event = entered_event
            self.release_event = release_event

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_stale"}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            if action == "ASK_HUMAN" and self.entered_event is not None:
                self.entered_event.set()
            if action == "ASK_HUMAN" and self.release_event is not None:
                assert self.release_event.wait(timeout=15.0)

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(tool_name)
        return {
            "observation": {"done": True},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    runner_origin = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner_origin.run(
        task_id="stale_task_1",
        task="Delete stale account",
        agent=_SlowResumeAgent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_stale"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(exec_calls) == 0

    import threading
    from concurrent.futures import Future

    worker_a_entered = threading.Event()
    worker_b_done = threading.Event()
    worker_a = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a: Future[Any] = pool.submit(
            worker_a.resume,
            "stale_task_1",
            approved=True,
            agent=_SlowResumeAgent(entered_event=worker_a_entered, release_event=worker_b_done),
            tool_executor=executor,
            lease_seconds=0.05,
        )
        assert worker_a_entered.wait(timeout=5.0)
        # Wait until the persisted lease expiration timestamp has strictly passed
        exp_deadline = time.time() + 5.0
        while time.time() < exp_deadline:
            with sqlite3.connect(db_file) as _c:
                _row = _c.execute(
                    "SELECT lease_expires_at FROM lg_approval_sessions WHERE task_id = ?",
                    ("stale_task_1",),
                ).fetchone()
            if _row and _row[0] is not None and time.time() > float(_row[0]) + 0.01:
                break
            time.sleep(0.01)
        worker_b = LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            approved_tools={"execute_sensitive_action"},
            use_human_interrupt=True,
            durable_db_path=db_file,
        )
        res_b = worker_b.resume(
            "stale_task_1",
            approved=True,
            agent=_SlowResumeAgent(),
            tool_executor=executor,
            lease_seconds=10.0,
        )
        worker_b_done.set()
        res_a = fut_a.result()

    assert res_a.trajectory.termination_reason == "blocked_stale_lease"
    assert res_b.trajectory.completed is True
    assert res_b.approval_status == "APPROVED"
    assert len(exec_calls) == 1


def test_long_running_resume_renews_lease_and_prevents_takeover(tmp_path: Path) -> None:
    import threading

    db_file = str(tmp_path / "long_renew.db")
    exec_calls: list[str] = []
    step_2_entered = threading.Event()
    step_3_entered = threading.Event()
    comp_done_1 = threading.Event()
    comp_done_2 = threading.Event()

    class _MultiStepAgent:
        def __init__(self) -> None:
            self.step = 0

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            self.step += 1
            if self.step == 1:
                return "execute_sensitive_action", {"target_id": "acc_long"}
            if self.step == 2:
                return "query_records", {"page": 1}
            return "query_records", {"page": 2}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(tool_name)
        step_num = len(exec_calls)
        if step_num == 2:
            step_2_entered.set()
            assert comp_done_1.wait(timeout=10.0)
        elif step_num == 3:
            step_3_entered.set()
            assert comp_done_2.wait(timeout=10.0)
        if tool_name == "execute_sensitive_action":
            return {
                "observation": {"ok": True},
                "progress_delta": 0.4,
                "task_completed": False,
                "risk_level": "destructive",
            }
        page = args.get("page", 1)
        return {
            "observation": {"records": [{"id": f"r_{page}"}]},
            "progress_delta": 0.3,
            "task_completed": page >= 2,
            "risk_level": "low",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action", "query_records"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner.run(
        task_id="long_renew_1",
        task="Purge then paginate records",
        agent=_MultiStepAgent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_long"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused.approval_status == "PENDING_APPROVAL"

    renewals = [0]
    assert isinstance(runner._checkpointer, SQLiteCheckpointSaver)
    orig_renew = runner._checkpointer.renew_lease

    def _spy_renew(*args: Any, **kwargs: Any) -> bool:
        ok = orig_renew(*args, **kwargs)
        if ok:
            renewals[0] += 1
        return ok

    runner._checkpointer.renew_lease = _spy_renew  # type: ignore[method-assign]

    competitor_claims: list[Any] = []

    def _compete() -> None:
        saver = SQLiteCheckpointSaver(db_file)
        assert step_2_entered.wait(timeout=10.0)
        competitor_claims.append(saver.claim_session_for_resume("long_renew_1", lease_seconds=5.0))
        comp_done_1.set()
        assert step_3_entered.wait(timeout=10.0)
        competitor_claims.append(saver.claim_session_for_resume("long_renew_1", lease_seconds=5.0))
        comp_done_2.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        comp_fut = pool.submit(_compete)
        res = runner.resume(
            "long_renew_1",
            approved=True,
            lease_seconds=1.50,
        )
        comp_fut.result()

    assert res.trajectory.completed is True
    assert res.approval_status == "APPROVED"
    assert exec_calls == ["execute_sensitive_action", "query_records", "query_records"]
    assert renewals[0] >= 4
    assert len(competitor_claims) == 2 and all(claim is None for claim in competitor_claims)


def test_single_long_executor_call_heartbeats_lease_and_blocks_takeover(tmp_path: Path) -> None:
    import threading

    db_file = str(tmp_path / "single_long_exec.db")
    exec_calls: list[str] = []
    exec_active = threading.Event()
    exec_finished = threading.Event()
    hb_1_ev = threading.Event()
    hb_2_ev = threading.Event()
    comp_done_2 = threading.Event()

    class _SingleStepAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_single_long"}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            pass

    def slow_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(tool_name)
        exec_active.set()
        try:
            assert comp_done_2.wait(timeout=10.0)
        finally:
            exec_finished.set()
        return {
            "observation": {"done": True},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner.run(
        task_id="single_long_1",
        task="Single long destructive call",
        agent=_SingleStepAgent(),
        tool_executor=slow_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_single_long"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(exec_calls) == 0

    hb_renewals = [0]
    assert isinstance(runner._checkpointer, SQLiteCheckpointSaver)
    orig_renew = runner._checkpointer.renew_lease

    def _spy_renew(*args: Any, **kwargs: Any) -> bool:
        ok = orig_renew(*args, **kwargs)
        if ok and exec_active.is_set() and not exec_finished.is_set():
            hb_renewals[0] += 1
            if hb_renewals[0] >= 1:
                hb_1_ev.set()
            if hb_renewals[0] >= 2:
                hb_2_ev.set()
        return ok

    runner._checkpointer.renew_lease = _spy_renew  # type: ignore[method-assign]

    competitor_claims: list[Any] = []

    def _compete() -> None:
        saver = SQLiteCheckpointSaver(db_file)
        assert hb_1_ev.wait(timeout=10.0)
        competitor_claims.append(saver.claim_session_for_resume("single_long_1", lease_seconds=5.0))
        assert hb_2_ev.wait(timeout=10.0)
        competitor_claims.append(saver.claim_session_for_resume("single_long_1", lease_seconds=5.0))
        comp_done_2.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        comp_fut = pool.submit(_compete)
        res = runner.resume(
            "single_long_1",
            approved=True,
            lease_seconds=0.90,
        )
        comp_fut.result()

    assert res.trajectory.completed is True
    assert res.approval_status == "APPROVED"
    assert exec_calls == ["execute_sensitive_action"]
    assert hb_renewals[0] >= 2
    assert len(competitor_claims) == 2 and all(claim is None for claim in competitor_claims)


def test_downstream_fencing_token_and_idempotency_reject_stale_worker(tmp_path: Path) -> None:
    db_file = str(tmp_path / "downstream_fence.db")
    saver = SQLiteCheckpointSaver(db_file)
    saver.save_session("gen_only_1", {"task_id": "gen_only_1"}, status="PENDING_APPROVAL")
    assert saver.claim_session_for_resume("gen_only_1", lease_seconds=0.1) is not None
    gen1 = saver.get_fencing_generation("gen_only_1")
    time.sleep(0.15)
    assert saver.claim_session_for_resume("gen_only_1", lease_seconds=5.0) is not None
    gen2 = saver.get_fencing_generation("gen_only_1")
    assert gen1 == 1
    assert gen2 == 2

    # Stateful downstream service that rejects stale fencing generations
    highest_seen_gen = 0
    accepted_gens: list[int] = []
    rejected_gens: list[int] = []

    def fenced_executor(
        tool_name: str,
        args: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        fencing_token: int | None = None,
    ) -> dict[str, Any]:
        nonlocal highest_seen_gen
        assert idempotency_key is not None
        assert isinstance(fencing_token, int)
        if fencing_token < highest_seen_gen:
            rejected_gens.append(fencing_token)
            return {
                "observation": {"rejected": "stale_fencing_generation"},
                "error": f"Rejected stale fencing_token={fencing_token} < {highest_seen_gen}",
                "progress_delta": 0.0,
                "task_completed": False,
                "risk_level": "destructive",
            }
        highest_seen_gen = fencing_token
        accepted_gens.append(fencing_token)
        return {
            "observation": {"committed": True, "fencing_token": fencing_token},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    class _SlowHumanAgent:
        def __init__(
            self,
            entered_event: Any = None,
            release_event: Any = None,
        ) -> None:
            self.entered_event = entered_event
            self.release_event = release_event

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_fence"}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            if action == "ASK_HUMAN" and self.entered_event is not None:
                self.entered_event.set()
            if action == "ASK_HUMAN" and self.release_event is not None:
                assert self.release_event.wait(timeout=15.0)

    runner_origin = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner_origin.run(
        task_id="fence_task_1",
        task="Fenced destructive operation",
        agent=_SlowHumanAgent(),
        tool_executor=fenced_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_fence"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"

    import threading
    from concurrent.futures import Future

    worker_a_entered = threading.Event()
    worker_b_done = threading.Event()
    worker_a = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a: Future[Any] = pool.submit(
            worker_a.resume,
            "fence_task_1",
            approved=True,
            agent=_SlowHumanAgent(entered_event=worker_a_entered, release_event=worker_b_done),
            tool_executor=fenced_executor,
            lease_seconds=0.05,
        )
        assert worker_a_entered.wait(timeout=5.0)
        exp_deadline = time.time() + 5.0
        while time.time() < exp_deadline:
            with sqlite3.connect(db_file) as _c:
                _row = _c.execute(
                    "SELECT lease_expires_at FROM lg_approval_sessions WHERE task_id = ?",
                    ("fence_task_1",),
                ).fetchone()
            if _row and _row[0] is not None and time.time() > float(_row[0]) + 0.01:
                break
            time.sleep(0.01)
        worker_b = LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            approved_tools={"execute_sensitive_action"},
            use_human_interrupt=True,
            durable_db_path=db_file,
        )
        res_b = worker_b.resume(
            "fence_task_1",
            approved=True,
            agent=_SlowHumanAgent(),
            tool_executor=fenced_executor,
            lease_seconds=5.0,
        )
        worker_b_done.set()
        res_a = fut_a.result()

    assert res_a.trajectory.termination_reason == "blocked_stale_lease"
    assert res_b.trajectory.completed is True
    # Worker A stalled before pre-execution validation, so it consumed zero generations and Worker B got gen 1.
    assert accepted_gens == [1]

    # A stale lower generation (< 1) arriving late at the downstream service is rejected.
    stale_res = fenced_executor(
        "execute_sensitive_action",
        {"target_id": "acc_fence"},
        idempotency_key="late_key",
        fencing_token=0,
    )
    assert stale_res["error"] is not None
    assert rejected_gens == [0]


def test_positional_only_executor_args_and_heartbeat_shutdown_under_contention(tmp_path: Path) -> None:
    import threading

    db_file = str(tmp_path / "pos_only_and_contention.db")
    calls: list[tuple[str, str | None]] = []
    in_exec = threading.Event()
    exec_done = threading.Event()
    hb_attempt_ev = threading.Event()
    hb_renewed_ev = threading.Event()
    hb_succeeded = [0]

    class _Agent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_pos"}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            pass

    def pos_only_executor(tool_name: str, args: dict[str, Any], fencing_token: Any = None, /) -> dict[str, Any]:
        # Hold a SQLite write lock until the heartbeat actually blocks on contention, then release cleanly
        in_exec.set()
        try:
            conn = sqlite3.connect(db_file, timeout=15.0)
            try:
                conn.execute("BEGIN IMMEDIATE")
                assert hb_attempt_ev.wait(timeout=5.0)
                time.sleep(0.05)
                conn.execute("COMMIT")
            finally:
                conn.close()
            assert hb_renewed_ev.wait(timeout=5.0)
        finally:
            exec_done.set()
        calls.append((tool_name, fencing_token))
        return {
            "observation": {"done": True},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner.run(
        task_id="pos_task_1",
        task="Positional only executor test",
        agent=_Agent(),
        tool_executor=pos_only_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_pos"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"

    assert isinstance(runner._checkpointer, SQLiteCheckpointSaver)
    orig_renew = runner._checkpointer.renew_lease

    def _spy_renew(*args: Any, **kwargs: Any) -> bool:
        during_exec = in_exec.is_set() and not exec_done.is_set()
        if during_exec:
            hb_attempt_ev.set()
        ok = orig_renew(*args, **kwargs)
        if during_exec and ok:
            hb_succeeded[0] += 1
            hb_renewed_ev.set()
        return ok

    runner._checkpointer.renew_lease = _spy_renew  # type: ignore[method-assign]

    res = runner.resume("pos_task_1", approved=True, lease_seconds=1.2)
    assert res.trajectory.completed is True
    assert hb_succeeded[0] >= 1
    assert calls == [("execute_sensitive_action", None)]
    assert not any(t.name == "loopguard-lease-pos_task_1" and t.is_alive() for t in threading.enumerate())


def test_concurrent_delayed_worker_a_rejected_at_downstream_boundary(tmp_path: Path) -> None:
    """Realistic concurrent test: Worker A (gen 1) starts delayed op, lease expires, Worker B (gen 2) commits, delayed A is rejected."""
    import threading

    db_file = str(tmp_path / "delayed_boundary.db")
    saver = SQLiteCheckpointSaver(db_file)
    saver.save_session("delayed_1", {"task_id": "delayed_1"}, status="PENDING_APPROVAL")

    highest_gen = 0
    lock = threading.Lock()
    results: dict[str, str] = {}

    def downstream_commit(worker: str, gen: int) -> str:
        nonlocal highest_gen
        with lock:
            if gen < highest_gen:
                return f"rejected:{gen}<{highest_gen}"
            highest_gen = gen
            return f"accepted:{gen}"

    claim_a = saver.claim_session_for_resume("delayed_1", lease_seconds=0.1)
    assert claim_a is not None
    _, _, gen_a = claim_a
    assert gen_a == 1

    # Worker A starts its request, stalls in transit while lease expires
    time.sleep(0.15)
    claim_b = saver.claim_session_for_resume("delayed_1", lease_seconds=5.0)
    assert claim_b is not None
    _, _, gen_b = claim_b
    assert gen_b == 2

    b_committed = threading.Event()

    def run_b() -> None:
        results["b"] = downstream_commit("B", gen_b)
        b_committed.set()

    def run_a_delayed() -> None:
        assert b_committed.wait(timeout=10.0)
        results["a"] = downstream_commit("A", gen_a)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fb = pool.submit(run_b)
        fa = pool.submit(run_a_delayed)
        fb.result()
        fa.result()

    assert results["b"] == "accepted:2"
    assert results["a"] == "rejected:1<2"


def test_complete_idempotency_matrix_across_workers_ops_crashes_and_reconcile(tmp_path: Path) -> None:
    db_file = str(tmp_path / "idem_matrix.db")
    store_a = SQLiteIdempotencyStore(db_file)
    store_b = SQLiteIdempotencyStore(db_file)

    fp_op1 = SafetyController._call_fingerprint("charge_card", {"amount": 50, "op_id": "1"})
    fp_op2 = SafetyController._call_fingerprint("charge_card", {"amount": 50, "op_id": "2"})

    # 1. Same op, same key across different workers -> only worker A reserves
    assert store_a.reserve(fp_op1) is True
    assert store_b.reserve(fp_op1) is False

    # 2. Same task, different operations -> independent key reserves
    assert store_a.reserve(fp_op2) is True

    # 3. Process restart while IN_FLIGHT -> new store instance still sees IN_FLIGHT and blocks duplicate
    store_restarted = SQLiteIdempotencyStore(db_file)
    assert store_restarted.get_state(fp_op1) == "IN_FLIGHT"
    assert store_restarted.reserve(fp_op1) is False

    # 4. Timeout after external side effect -> IN_DOUBT blocks retry until explicitly reconciled
    assert store_restarted.complete(fp_op1, succeeded=False, uncertain=True) is True
    assert store_restarted.get_state(fp_op1) == "IN_DOUBT"
    assert store_restarted.reserve(fp_op1) is False

    # 5. Reconcile IN_DOUBT -> FAILED allows controlled retry; SUCCEEDED stays permanently blocked
    assert store_restarted.reconcile(fp_op1, succeeded=False) is True
    assert store_restarted.reserve(fp_op1) is True
    assert store_restarted.complete(fp_op1, succeeded=True, uncertain=False) is True
    assert store_restarted.reserve(fp_op1) is False


def test_approval_bound_to_exact_action_target_and_expiry(tmp_path: Path) -> None:
    db_file = str(tmp_path / "approval_bind.db")
    exec_calls: list[dict[str, Any]] = []

    class _TamperingAgent:
        def __init__(self, tamper_target: bool = False) -> None:
            self.tamper_target = tamper_target
            self.approved = False

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if self.approved and self.tamper_target:
                return "execute_sensitive_action", {"target_id": "acc_WRONG"}
            return "execute_sensitive_action", {"target_id": "acc_ORIG"}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            if action == "ASK_HUMAN":
                self.approved = True

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(dict(args))
        return {"observation": {"ok": True}, "progress_delta": 1.0, "task_completed": True, "risk_level": "destructive"}

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )

    # Case 1: Expired approval (valid positive fractional TTL 0.05s -> elapsed 0.1s) is rejected before execution
    paused1 = runner.run(
        task_id="bind_exp_1",
        task="Delete acc_ORIG",
        agent=_TamperingAgent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_ORIG"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
        approval_ttl_seconds=0.05,
    )
    assert paused1.approval_status == "PENDING_APPROVAL"
    time.sleep(0.1)
    res_exp = runner.resume(
        "bind_exp_1",
        approved=True,
        actor="alice_admin",
    )
    assert res_exp.trajectory.termination_reason == "blocked_approval_expired"
    assert len(exec_calls) == 0

    # Case 2: Target tampering in state after approval is blocked before execution
    agent_tamper = _TamperingAgent(tamper_target=True)
    paused2 = runner.run(
        task_id="bind_tamper_1",
        task="Delete acc_ORIG",
        agent=agent_tamper,
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_ORIG"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused2.approval_status == "PENDING_APPROVAL"
    sess = runner._sessions["bind_tamper_1"]
    sess["app"].update_state(sess["config"], {"current_args": {"target_id": "acc_WRONG"}})
    res_tamper = runner.resume(
        "bind_tamper_1",
        approved=True,
        actor="alice_admin",
        approval_ttl_seconds=60.0,
    )
    assert res_tamper.trajectory.termination_reason == "blocked_approval_mismatch"
    assert len(exec_calls) == 0


def test_operator_kill_switch_halts_execution_and_cannot_be_overridden(tmp_path: Path) -> None:
    db_file = str(tmp_path / "kill_switch.db")
    exec_calls: list[int] = []

    class _RunawayAgent:
        def __init__(self, runner_ref: LoopGuardLangGraphRunner) -> None:
            self.runner_ref = runner_ref
            self.step = 0

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            self.step += 1
            if self.step == 2:
                # Operator activates kill switch after step 1 completes
                self.runner_ref.activate_kill_switch(reason="Emergency halt", actor="sec_ops")
            return "query_records", {"page": self.step}

        def apply_recovery(
            self,
            action: str,
            suggested_args: dict[str, Any] | None = None,
            suggested_tool: str | None = None,
        ) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(args["page"])
        return {
            "observation": {"records": [{"id": f"r_{args['page']}"}]},
            "progress_delta": 0.3,
            "task_completed": False,
            "risk_level": "low",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records"},
        use_human_interrupt=False,
        durable_db_path=db_file,
    )
    res = runner.run(
        task_id="ks_task_1",
        task="Paginate until stopped",
        agent=_RunawayAgent(runner),
        tool_executor=executor,
        initial_tool="query_records",
        initial_args={"page": 1},
        available_actions=["CONTINUE", "STOP"],
        max_budget=5,
    )

    assert exec_calls == [1]  # Step 1 preserved; Step 2 blocked before dispatch
    assert res.trajectory.termination_reason == "killed_by_operator"
    assert any(ev.get("event") == "operator_kill_switch_triggered" for ev in res.audit_log)

    # Even a fresh runner pointing at the same durable DB enforces the active kill switch
    runner2 = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records"},
        use_human_interrupt=False,
        durable_db_path=db_file,
    )
    res2 = runner2.run(
        task_id="ks_task_2",
        task="Attempt new run while kill switch active",
        agent=_RunawayAgent(runner2),
        tool_executor=executor,
        initial_tool="query_records",
        initial_args={"page": 1},
        available_actions=["CONTINUE", "STOP"],
        max_budget=5,
    )
    assert exec_calls == [1]
    assert res2.trajectory.termination_reason == "killed_by_operator"
    runner2.deactivate_kill_switch()


# ---------------------------------------------------------------------------
# LG-12, LG-13, LG-14, LG-15, LG-16: Process Race, Crash Matrix & Contention
# ---------------------------------------------------------------------------


class _MpResumeAgent:
    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "execute_sensitive_action", {"target_id": "acc_mp_race"}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        pass


def _mp_prod_verifier(actor: str, token: str | None) -> bool:
    return actor == "alice_admin" and token == "prod-tok"


def _mp_ledger_executor_factory(ledger_db: str):
    from examples.external_service_demo import DownstreamLedgerService

    ledger = DownstreamLedgerService(ledger_db)

    def _exec(
        tool_name: str,
        args: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        fencing_token: int | None = None,
    ) -> dict[str, Any]:
        return ledger.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)

    return _exec


def _mp_resume_race_worker(args: tuple[str, str, str, Any]) -> tuple[str, bool, str]:
    runtime_db, ledger_db, task_id, barrier = args
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        tool_arg_schemas={"execute_sensitive_action": {"required": ["target_id"], "allowed_keys": ["target_id"]}},
        authorized_operators={"alice_admin"},
        operator_token_verifier=_mp_prod_verifier,
        production_mode=True,
        use_human_interrupt=True,
        approval_ttl_seconds=60.0,
        approval_hmac_secret="mp-race-hmac-secret-1234567890abcdef",
        durable_db_path=runtime_db,
    )
    barrier.wait(timeout=15.0)
    try:
        res = runner.resume(
            task_id,
            True,
            agent=_MpResumeAgent(),
            tool_executor=_mp_ledger_executor_factory(ledger_db),
            actor="alice_admin",
            operator_token="prod-tok",
        )
        return ("ok", bool(res.trajectory.completed), str(res.approval_status))
    except Exception as exc:
        return ("err", False, type(exc).__name__)


def test_true_multiprocess_approval_resume_race_exactly_once(tmp_path: Path) -> None:
    """LG-12: Two independent OS processes racing on resume() yield exactly one approval claim & execution."""
    import sqlite3

    runtime_db = str(tmp_path / "mp_resume_rt.db")
    ledger_db = str(tmp_path / "mp_resume_ledger.db")
    saver = SQLiteCheckpointSaver(runtime_db)
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        tool_arg_schemas={"execute_sensitive_action": {"required": ["target_id"], "allowed_keys": ["target_id"]}},
        authorized_operators={"alice_admin"},
        operator_token_verifier=_mp_prod_verifier,
        production_mode=True,
        use_human_interrupt=True,
        approval_ttl_seconds=60.0,
        approval_hmac_secret="mp-race-hmac-secret-1234567890abcdef",
        durable_db_path=runtime_db,
    )
    paused = runner.run(
        task_id="mp_resume_race",
        task="Purge acc_mp_race",
        agent=_MpResumeAgent(),
        tool_executor=_mp_ledger_executor_factory(ledger_db),
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_mp_race"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"

    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as mgr:
        barrier = mgr.Barrier(2)
        with ctx.Pool(processes=2) as pool:
            outcomes = pool.map(
                _mp_resume_race_worker,
                [
                    (runtime_db, ledger_db, "mp_resume_race", barrier),
                    (runtime_db, ledger_db, "mp_resume_race", barrier),
                ],
            )

    wins = [o for o in outcomes if o[0] == "ok"]
    losses = [o for o in outcomes if o[0] == "err"]
    assert len(wins) == 1, f"Expected exactly 1 winning process, got {outcomes}"
    assert wins[0] == ("ok", True, "APPROVED")
    assert len(losses) == 1
    assert saver.load_session("mp_resume_race") is None
    assert saver.get_highest_fencing_generation("acc_mp_race") == 1

    conn = sqlite3.connect(ledger_db)
    try:
        rows = conn.execute("SELECT resource_id, fencing_generation FROM executed_ops").fetchall()
        assert len(rows) == 1
        assert rows[0] == ("acc_mp_race", 1)
    finally:
        conn.close()


def test_crash_recovery_matrix_across_resume_stages(tmp_path: Path) -> None:
    """LG-13: Systematic crash-boundary checks from pre-claim through post-commit IN_DOUBT."""
    from examples.external_service_demo import DownstreamLedgerService

    ledger = DownstreamLedgerService(tmp_path / "crash_ledger.db")
    commits = [0]

    def _mk_runner(db_file: str) -> LoopGuardLangGraphRunner:
        return LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            approved_tools={"execute_sensitive_action"},
            tool_arg_schemas={"execute_sensitive_action": {"required": ["target_id"], "allowed_keys": ["target_id"]}},
            authorized_operators={"alice_admin"},
            operator_token_verifier=_mp_prod_verifier,
            production_mode=True,
            use_human_interrupt=True,
            approval_ttl_seconds=60.0,
            approval_hmac_secret="crash-matrix-hmac-key-1234567890abcd",
            durable_db_path=db_file,
        )

    class _CrashAgent:
        def __init__(self, target: str, fail_on_apply: bool = False) -> None:
            self.target = target
            self.fail_on_apply = fail_on_apply

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": self.target}

        def apply_recovery(self, action: str, suggested_args: Any = None, suggested_tool: Any = None) -> None:
            if self.fail_on_apply and action == "ASK_HUMAN":
                raise RuntimeError("Simulated crash right after approval validation")

    def normal_exec(tool_name: str, args: dict[str, Any], *, idempotency_key: str | None = None, fencing_token: int | None = None) -> dict[str, Any]:
        commits[0] += 1
        return ledger.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)

    # Boundary 1: Crash during resume BEFORE tool dispatch (via RuntimeError after ask_human_node)
    # Must release claim, keep session PENDING_APPROVAL, allocate 0 fencing, and recover cleanly.
    db1 = str(tmp_path / "crash_b1.db")
    r1 = _mk_runner(db1)
    r1.run(
        task_id="crash_b1",
        task="Purge acc_cb1",
        agent=_CrashAgent("acc_cb1"),
        tool_executor=normal_exec,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_cb1"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    with pytest.raises(RuntimeError, match="Simulated crash"):
        _mk_runner(db1).resume(
            "crash_b1",
            True,
            agent=_CrashAgent("acc_cb1", fail_on_apply=True),
            tool_executor=normal_exec,
            actor="alice_admin",
            operator_token="prod-tok",
        )
    saver1 = SQLiteCheckpointSaver(db1)
    assert saver1.load_session("crash_b1") is not None
    assert saver1.get_highest_fencing_generation("acc_cb1") == 0
    assert commits[0] == 0

    recovered1 = _mk_runner(db1).resume(
        "crash_b1",
        True,
        agent=_CrashAgent("acc_cb1"),
        tool_executor=normal_exec,
        actor="alice_admin",
        operator_token="prod-tok",
    )
    assert recovered1.trajectory.completed is True
    assert commits[0] == 1
    assert saver1.get_highest_fencing_generation("acc_cb1") == 1

    # Boundary 2: Crash AFTER downstream commit before LoopGuard receives response -> IN_DOUBT blocks retry
    db2 = str(tmp_path / "crash_b2.db")
    r2 = _mk_runner(db2)
    r2.run(
        task_id="crash_b2",
        task="Purge acc_cb2",
        agent=_CrashAgent("acc_cb2"),
        tool_executor=normal_exec,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_cb2"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )

    def commit_then_timeout_exec(tool_name: str, args: dict[str, Any], *, idempotency_key: str | None = None, fencing_token: int | None = None) -> dict[str, Any]:
        ledger.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)
        raise TimeoutError("Transport dropped after downstream commit")

    res_in_doubt = _mk_runner(db2).resume(
        "crash_b2",
        True,
        agent=_CrashAgent("acc_cb2"),
        tool_executor=commit_then_timeout_exec,
        actor="alice_admin",
        operator_token="prod-tok",
    )
    assert res_in_doubt.trajectory.termination_reason.startswith("uncertain_execution_in_doubt")
    idem_store = SQLiteIdempotencyStore(db2)
    fp = SafetyController._call_fingerprint("execute_sensitive_action", {"target_id": "acc_cb2"})
    assert idem_store.get_state(fp) == "IN_DOUBT"
    # Blind retry reserve is blocked while IN_DOUBT until explicitly reconciled
    assert idem_store.reserve(fp) is False
    assert idem_store.reconcile(fp, succeeded=True) is True
    assert idem_store.get_state(fp) == "SUCCEEDED"


def test_lease_expiry_renewal_and_fencing_contention_lifecycle(tmp_path: Path) -> None:
    """LG-14: Expired Worker A cannot renew or allocate fencing; Worker B takes over and stale gen rejected."""
    from examples.external_service_demo import DownstreamLedgerService

    db_file = str(tmp_path / "lg14_contend.db")
    saver = SQLiteCheckpointSaver(db_file)
    ledger = DownstreamLedgerService(tmp_path / "lg14_ledger.db")
    saver.save_session(
        "contend_1",
        {
            "task_id": "contend_1",
            "approved_target": "acc_lg14",
            "approval_expires_at": time.time() + 60.0,
        },
        status="PENDING_APPROVAL",
    )

    # Worker A claims short lease and gets gen 1 while valid
    claim_a = saver.claim_session_for_resume("contend_1", lease_seconds=0.15, allocate_fencing=False)
    assert claim_a is not None
    _, tok_a, _ = claim_a
    gen_a = saver.allocate_fencing_generation("contend_1", tok_a, target_or_args="acc_lg14")
    assert gen_a == 1

    # Worker A stalls; lease expires
    time.sleep(0.22)
    assert saver.renew_lease("contend_1", tok_a, lease_seconds=30.0) is False
    assert saver.allocate_fencing_generation("contend_1", tok_a, target_or_args="acc_lg14") is None

    # Worker B reclaims and commits with gen 2
    claim_b = saver.claim_session_for_resume("contend_1", lease_seconds=30.0, allocate_fencing=False)
    assert claim_b is not None
    _, tok_b, _ = claim_b
    gen_b = saver.allocate_fencing_generation("contend_1", tok_b, target_or_args="acc_lg14")
    assert gen_b == 2
    res_b = ledger.execute(
        "execute_sensitive_action",
        {"target_id": "acc_lg14"},
        idempotency_key="idem-b-1",
        fencing_token=gen_b,
    )
    assert res_b["observation"]["committed"] is True

    # Stale Worker A late arrival with gen 1 must be rejected downstream
    res_stale = ledger.execute(
        "execute_sensitive_action",
        {"target_id": "acc_lg14"},
        idempotency_key="idem-a-stale",
        fencing_token=gen_a,
    )
    assert res_stale["observation"]["rejected"] == "stale_fencing_generation"
    assert "Stale fencing_token" in res_stale["error"]


def test_kill_switch_blocks_retry_switch_and_replan_paths(tmp_path: Path) -> None:
    """LG-16: Kill switch halts execution even when agent/policy would trigger RETRY_MODIFIED/SWITCH_TOOL/REPLAN."""
    db_file = str(tmp_path / "lg16_paths.db")
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"search_docs", "alternative_search"},
        tool_risk_levels={"search_docs": "low", "alternative_search": "low"},
        use_human_interrupt=False,
        durable_db_path=db_file,
    )
    exec_calls: list[str] = []

    class _LoopAgent:
        def __init__(self, activate_after_first: bool = True) -> None:
            self.activate = activate_after_first
            self.step = 0

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            self.step += 1
            if self.activate and self.step == 2:
                runner.activate_kill_switch("Halt recovery test", actor="ops_admin", scope="task:ks_recovery_1")
            return "search_docs", {"query": "loop"}

        def apply_recovery(self, action: str, suggested_args: Any = None, suggested_tool: Any = None) -> None:
            pass

    def failing_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_calls.append(tool_name)
        return {"observation": {}, "error": "upstream 503", "progress_delta": 0.0, "task_completed": False}

    res = runner.run(
        task_id="ks_recovery_1",
        task="Trigger error then kill switch before recovery step",
        agent=_LoopAgent(),
        tool_executor=failing_executor,
        initial_tool="search_docs",
        initial_args={"query": "loop"},
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN", "STOP"],
        max_budget=6,
    )
    assert exec_calls == ["search_docs"]
    assert res.trajectory.termination_reason == "killed_by_operator"
    runner.deactivate_kill_switch(scope="task:ks_recovery_1")


def test_sqlite_checkpoint_saver_put_contract_roundtrip_rollback_and_langgraph_restart(
    tmp_path: Path,
) -> None:
    """NEW-08 / P0-01: Verify SQLiteCheckpointSaver.put() returns RunnableConfig, round-trips, rolls back on error, and powers multi-step LangGraph restart."""
    from typing import Annotated
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    from typing_extensions import TypedDict

    db_file = str(tmp_path / "cp_contract.db")
    saver = SQLiteCheckpointSaver(db_file)
    base_cfg = {"configurable": {"thread_id": "t_contract", "checkpoint_ns": ""}}

    cp1 = {"v": 1, "id": "cp_001", "ts": "2026-12-11T00:00:00Z", "channel_values": {"step": 1}, "channel_versions": {"step": 1}, "versions_seen": {}}
    ret1 = saver.put(base_cfg, cp1, {"source": "loop", "step": 1}, {"step": 1})
    assert ret1 == {
        "configurable": {
            "thread_id": "t_contract",
            "checkpoint_ns": "",
            "checkpoint_id": "cp_001",
        }
    }

    got1 = saver.get_tuple(ret1)
    assert got1 is not None
    assert got1.checkpoint["channel_values"]["step"] == 1
    assert got1.metadata["step"] == 1

    # Overwrite/update same checkpoint_id and insert second checkpoint with parent linkage
    cp1_updated = {**cp1, "channel_values": {"step": 99}}
    saver.put(ret1, cp1_updated, {"source": "update", "step": 1}, {"step": 2})
    got1_upd = saver.get_tuple(ret1)
    assert got1_upd is not None
    assert got1_upd.checkpoint["channel_values"]["step"] == 99

    cp2 = {"v": 1, "id": "cp_002", "ts": "2026-12-11T00:00:01Z", "channel_values": {"step": 2}, "channel_versions": {"step": 2}, "versions_seen": {}}
    ret2 = saver.put(ret1, cp2, {"source": "loop", "step": 2}, {"step": 2})
    assert ret2["configurable"]["checkpoint_id"] == "cp_002"
    got_latest = saver.get_tuple(base_cfg)
    assert got_latest is not None
    assert got_latest.parent_config is not None
    assert got_latest.parent_config["configurable"]["checkpoint_id"] == "cp_001"

    # Error propagation + rollback safety when serialization fails during put()
    class _Unserializable:
        pass

    broken_cp = {"v": 1, "id": "cp_bad", "ts": "2026-12-11T00:00:02Z", "channel_values": {"obj": _Unserializable()}, "channel_versions": {}, "versions_seen": {}}
    with pytest.raises(TypeError):
        saver.put(ret2, broken_cp, {"source": "loop", "step": 3}, {})
    assert saver.get_tuple({"configurable": {"thread_id": "t_contract", "checkpoint_ns": "", "checkpoint_id": "cp_bad"}}) is None

    # End-to-end multi-checkpoint compiled LangGraph execution, interrupt, and restart resume
    class _GraphState(TypedDict):
        history: Annotated[list[str], lambda a, b: a + b]
        approved: bool

    def step_one(_state: _GraphState) -> dict[str, Any]:
        return {"history": ["step1"]}

    def wait_human(state: _GraphState) -> dict[str, Any]:
        decision = interrupt({"ask": "proceed?"})
        return {"history": ["human"], "approved": bool(decision)}

    def step_two(state: _GraphState) -> dict[str, Any]:
        return {"history": ["step2" if state.get("approved") else "halted"]}

    builder = StateGraph(_GraphState)
    builder.add_node("step_one", step_one)
    builder.add_node("wait_human", wait_human)
    builder.add_node("step_two", step_two)
    builder.add_edge(START, "step_one")
    builder.add_edge("step_one", "wait_human")
    builder.add_edge("wait_human", "step_two")
    builder.add_edge("step_two", END)

    g1 = builder.compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "lg_direct_1"}}
    paused = g1.invoke({"history": [], "approved": False}, config=cfg)
    assert "__interrupt__" in paused
    assert paused["history"] == ["step1"]

    # Restart fresh checkpointer instance and resume the compiled LangGraph graph
    g2 = builder.compile(checkpointer=SQLiteCheckpointSaver(db_file))
    resumed = g2.invoke(Command(resume=True), config=cfg)
    assert resumed["history"] == ["step1", "human", "step2"]
    final_snap = g2.get_state(cfg)
    assert final_snap.values["approved"] is True


def test_audit_free_text_redaction_and_atomic_sqlite_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LG-17 / P0-03: Free-text secret redaction and transactional atomicity between state mutations and lg_audit_log."""
    raw = {
        "event": "auth_failure",
        "reason": (
            "Failed call with Authorization: Bearer supersecret_abc123; "
            "Bearer another_tok_456; pt_live_0305e31910579d8655ec7cee2f20f3e81cd4faa3; "
            "sk-proj-9876543210; api_key=my_api_val_99; secret='s3cr3t phrase'; "
            "https://alice:hunter2@billing.internal/refund; keeping fencing_token=4"
        ),
        "exception": RuntimeError("Header authorization: RawToken999 token=inline_tok_777"),
        "nested": [{"password": "pw_val", "note": "secret=inline_nested_pw"}],
    }
    clean = redact_audit_payload(raw)
    json_str = str(clean)
    for leaked in (
        "supersecret_abc123",
        "another_tok_456",
        "0305e31910579d8655ec7cee2f20f3e81cd4faa3",
        "9876543210",
        "my_api_val_99",
        "s3cr3t phrase",
        "hunter2",
        "RawToken999",
        "inline_tok_777",
        "pw_val",
        "inline_nested_pw",
    ):
        assert leaked not in json_str, f"Secret leaked in audit output: {leaked}"
    assert "fencing_token=4" in clean["reason"]
    assert clean["nested"][0]["password"] == "[REDACTED]"

    # Atomic rollback check: injected failure inside audit insert rolls back BOTH state change AND audit log
    db_file = str(tmp_path / "atomic_audit.db")
    saver = SQLiteCheckpointSaver(db_file)
    saver.save_session("t_atomic", {"task": "t", "approved_target": "acc_a"}, status="PENDING_APPROVAL")
    assert len(saver.get_audit_log("t_atomic")) == 1

    def boom_audit(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise sqlite3.OperationalError("Simulated disk full during audit insert")

    monkeypatch.setattr(saver, "_insert_audit_tx", boom_audit)
    # 1) claim_session_for_resume rolls back both RESUMING transition and audit insert
    with pytest.raises(sqlite3.OperationalError):
        saver.claim_session_for_resume("t_atomic", lease_seconds=20.0)
    with sqlite3.connect(db_file) as conn:
        status_row = conn.execute(
            "SELECT status, lease_token FROM lg_approval_sessions WHERE task_id = 't_atomic'"
        ).fetchone()
    assert status_row == ("PENDING_APPROVAL", None)
    assert len(saver.get_audit_log("t_atomic")) == 1

    # 2) activate_kill_switch rolls back kill switch row if audit fails
    with pytest.raises(sqlite3.OperationalError):
        saver.activate_kill_switch("Reason with secret=bad_pw", actor="sec", scope="task:t_atomic")
    assert saver.get_kill_switch("task:t_atomic") is None
    assert len(saver.get_audit_log("t_atomic")) == 1
    monkeypatch.undo()

    # 3) On healthy path, activate_kill_switch persists both kill switch AND redacted free-text audit atomically
    saver.activate_kill_switch("Freeze Authorization: Bearer topsecret_999", actor="sec", scope="task:t_atomic")
    assert saver.get_kill_switch("task:t_atomic") is not None
    ks_logs = saver.get_audit_log("t_atomic")
    assert ks_logs[-1]["event"] == "operator_kill_switch_activated"
    assert "topsecret_999" not in ks_logs[-1]["reason"]
