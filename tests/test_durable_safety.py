"""Adversarial tests for distributed approval, restart trajectory restoration, idempotency, and pagination."""

import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from loopguard.adapters.durable_checkpoint import SQLiteCheckpointSaver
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

    claim1 = saver.claim_session_for_resume("lease_task_1", lease_seconds=0.05)
    assert claim1 is not None
    _, token1 = claim1

    # While lease is active, a second worker cannot claim
    assert saver.claim_session_for_resume("lease_task_1", lease_seconds=30.0) is None

    # After lease expires, worker 2 reclaims safely with a new fencing token
    time.sleep(0.1)
    claim2 = saver.claim_session_for_resume("lease_task_1", lease_seconds=30.0)
    assert claim2 is not None
    _, token2 = claim2
    assert token2 != token1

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
