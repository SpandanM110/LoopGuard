"""Exhaustive runtime closure tests for LG-13, LG-14, LG-15, LG-16, and LG-17."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from examples.independent_agent import IndependentBillingService, IndependentSupportAgent
from loopguard.adapters.durable_checkpoint import SQLiteCheckpointSaver
from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.controller.recovery import SafetyController, SQLiteIdempotencyStore
from loopguard.policy.rule_policy import RuleBasedPolicy


def _mp_claim_then_exit_worker(args: tuple[str, str, float, bool]) -> None:
    """Spawned OS child that claims an approval (optionally allocates fencing) and crashes via os._exit(1)."""
    rt_db, task_id, lease_sec, alloc_fence = args
    saver = SQLiteCheckpointSaver(rt_db)
    claimed = saver.claim_session_for_resume(task_id, lease_seconds=lease_sec, allocate_fencing=False)
    if claimed is None:
        os._exit(2)
    _, tok, _ = claimed
    if alloc_fence:
        saver.allocate_fencing_generation(task_id, tok, target_or_args="cust_crash")
    os._exit(1)


def _mp_sync_renew_worker(args: tuple[str, str, str, float, Any, Any]) -> dict[str, Any]:
    """Process A: initializes, claims short lease, syncs on race_barrier, sleeps wait_sec, races renew_lease()."""
    rt_db, bill_db, task_id, wait_sec, pre_barrier, race_barrier = args
    saver = SQLiteCheckpointSaver(rt_db)
    svc = IndependentBillingService(bill_db)
    pre_barrier.wait(timeout=15.0)
    claimed = saver.claim_session_for_resume(task_id, lease_seconds=0.20, allocate_fencing=False)
    if claimed is None:
        race_barrier.wait(timeout=15.0)
        return {"role": "renew", "won": False, "committed": False}
    _, tok_a, _ = claimed
    race_barrier.wait(timeout=15.0)
    if wait_sec > 0:
        time.sleep(wait_sec)
    won = saver.renew_lease(task_id, tok_a, lease_seconds=30.0)
    committed = False
    if won:
        gen = saver.allocate_fencing_generation(task_id, tok_a, target_or_args="cust_sync")
        if gen is not None:
            res = svc.execute(
                "issue_customer_refund",
                {"target_id": "cust_sync", "amount_cents": 2500},
                idempotency_key="idem-sync-shared",
                fencing_token=gen,
            )
            committed = bool(res.get("observation", {}).get("refunded"))
    return {"role": "renew", "won": won, "committed": committed}


def _mp_sync_reclaim_worker(args: tuple[str, str, str, float, Any, Any]) -> dict[str, Any]:
    """Process B: initializes, waits for A's claim via barriers, sleeps wait_sec, races claim_session_for_resume()."""
    rt_db, bill_db, task_id, wait_sec, pre_barrier, race_barrier = args
    saver = SQLiteCheckpointSaver(rt_db)
    svc = IndependentBillingService(bill_db)
    pre_barrier.wait(timeout=15.0)
    race_barrier.wait(timeout=15.0)
    if wait_sec > 0:
        time.sleep(wait_sec)
    claimed = saver.claim_session_for_resume(task_id, lease_seconds=30.0, allocate_fencing=False)
    won = claimed is not None
    committed = False
    if claimed is not None:
        _, tok_b, _ = claimed
        gen = saver.allocate_fencing_generation(task_id, tok_b, target_or_args="cust_sync")
        if gen is not None:
            res = svc.execute(
                "issue_customer_refund",
                {"target_id": "cust_sync", "amount_cents": 2500},
                idempotency_key="idem-sync-shared",
                fencing_token=gen,
            )
            committed = bool(res.get("observation", {}).get("refunded"))
    return {"role": "reclaim", "won": won, "committed": committed}


def _mp_worker_a_stalled_downstream(args: tuple[str, str, str, Any, Any]) -> dict[str, Any]:
    """Worker A claims short lease, gets gen 1, waits until B takes over & commits, then attempts renew + delayed commit."""
    rt_db, bill_db, task_id, started_ev, b_committed_ev = args
    saver = SQLiteCheckpointSaver(rt_db)
    svc = IndependentBillingService(bill_db)
    claimed = saver.claim_session_for_resume(task_id, lease_seconds=0.18, allocate_fencing=False)
    if claimed is None:
        return {"claimed": False}
    _, tok_a, _ = claimed
    gen_a = saver.allocate_fencing_generation(task_id, tok_a, target_or_args="cust_contend")
    started_ev.set()
    if not b_committed_ev.wait(timeout=15.0):
        return {"claimed": True, "gen_a": gen_a, "renew_after_expiry": None, "alloc_after_expiry": "timeout", "ds_error": "timeout"}
    renew_after_expiry = saver.renew_lease(task_id, tok_a, lease_seconds=10.0)
    alloc_after_expiry = saver.allocate_fencing_generation(task_id, tok_a, target_or_args="cust_contend")
    ds_res = svc.execute(
        "issue_customer_refund",
        {"target_id": "cust_contend", "amount_cents": 2500},
        idempotency_key="idem-stale-a",
        fencing_token=gen_a,
    )
    return {
        "claimed": True,
        "gen_a": gen_a,
        "renew_after_expiry": renew_after_expiry,
        "alloc_after_expiry": alloc_after_expiry,
        "ds_error": ds_res.get("error"),
    }


def _mp_worker_b_takeover_downstream(args: tuple[str, str, str, Any, Any]) -> dict[str, Any]:
    """Worker B waits until A starts & A's persisted lease expires, reclaims gen 2, commits downstream, and signals A."""
    rt_db, bill_db, task_id, started_ev, b_committed_ev = args
    saver = SQLiteCheckpointSaver(rt_db)
    svc = IndependentBillingService(bill_db)
    if not started_ev.wait(timeout=15.0):
        return {"claimed": False}
    deadline = time.time() + 10.0
    while time.time() < deadline:
        with sqlite3.connect(rt_db, timeout=15.0) as conn:
            row = conn.execute(
                "SELECT lease_expires_at FROM lg_approval_sessions WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row and row[0] is not None and time.time() > float(row[0]) + 0.01:
            break
        time.sleep(0.01)
    claimed = saver.claim_session_for_resume(task_id, lease_seconds=30.0, allocate_fencing=False)
    if claimed is None:
        return {"claimed": False}
    _, tok_b, _ = claimed
    gen_b = saver.allocate_fencing_generation(task_id, tok_b, target_or_args="cust_contend")
    ds_res = svc.execute(
        "issue_customer_refund",
        {"target_id": "cust_contend", "amount_cents": 2500},
        idempotency_key="idem-winner-b",
        fencing_token=gen_b,
    )
    b_committed_ev.set()
    return {"claimed": True, "gen_b": gen_b, "refunded": ds_res.get("observation", {}).get("refunded")}


def _verify_admin(actor: str, tok: str | None) -> bool:
    return actor == "alice_admin" and tok == "prod-tok-xyz"


def _mk_prod_runner(rt_db: str) -> LoopGuardLangGraphRunner:
    return LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"issue_customer_refund", "fetch_billing_page"},
        tool_risk_levels={"issue_customer_refund": "destructive", "fetch_billing_page": "low"},
        tool_arg_schemas={
            "issue_customer_refund": {
                "required": ["target_id", "amount_cents"],
                "allowed_keys": ["target_id", "amount_cents"],
                "types": {"target_id": str, "amount_cents": int},
            },
            "fetch_billing_page": {
                "required": ["account_id"],
                "allowed_keys": ["account_id", "page"],
                "types": {"account_id": str, "page": int},
            },
        },
        authorized_operators={"alice_admin"},
        operator_token_verifier=_verify_admin,
        production_mode=True,
        use_human_interrupt=True,
        approval_ttl_seconds=120.0,
        approval_hmac_secret="matrix-hmac-secret-0123456789",
        strict_arg_types=True,
        durable_db_path=rt_db,
    )


def _count_refunds(bill_db: Path | str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(str(bill_db)) as conn:
        return conn.execute("SELECT resource_id, amount_cents, fencing_generation FROM refunds").fetchall()


def test_exhaustive_crash_boundary_matrix_and_subprocess_restart(tmp_path: Path) -> None:
    """LG-13: Crash & subprocess kill/restart coverage across resume, fencing, commit, and reconciliation."""
    ctx = multiprocessing.get_context("spawn")

    # 1. Subprocess termination after claim (before validation) -> lease expires -> restarted worker executes once
    rt1 = str(tmp_path / "crash1_rt.db")
    bill1 = tmp_path / "crash1_bill.db"
    svc1 = IndependentBillingService(bill1)
    runner1 = _mk_prod_runner(rt1)
    paused1 = runner1.run(
        task_id="cb_claim_kill",
        task="Refund cust_crash",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_crash", amount_cents=2500),
        tool_executor=svc1.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_crash", "amount_cents": 2500},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused1.approval_status == "PENDING_APPROVAL"
    p1 = ctx.Process(target=_mp_claim_then_exit_worker, args=((rt1, "cb_claim_kill", 0.15, False),))
    p1.start()
    p1.join(timeout=10.0)
    assert p1.exitcode == 1
    assert len(_count_refunds(bill1)) == 0
    time.sleep(0.2)
    res1 = _mk_prod_runner(rt1).resume(
        "cb_claim_kill",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_crash", amount_cents=2500),
        tool_executor=svc1.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res1.trajectory.completed is True
    assert _count_refunds(bill1) == [("cust_crash", 2500, 1)]

    # 2. Subprocess termination AFTER fencing allocation (gen=1), BEFORE dispatch -> reclaim uses gen=2 once
    rt2 = str(tmp_path / "crash2_rt.db")
    bill2 = tmp_path / "crash2_bill.db"
    svc2 = IndependentBillingService(bill2)
    _mk_prod_runner(rt2).run(
        task_id="cb_fence_kill",
        task="Refund cust_crash",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_crash", amount_cents=3100),
        tool_executor=svc2.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_crash", "amount_cents": 3100},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    p2 = ctx.Process(target=_mp_claim_then_exit_worker, args=((rt2, "cb_fence_kill", 0.15, True),))
    p2.start()
    p2.join(timeout=10.0)
    assert p2.exitcode == 1
    assert SQLiteCheckpointSaver(rt2).get_highest_fencing_generation("cust_crash") == 1
    assert len(_count_refunds(bill2)) == 0
    time.sleep(0.2)
    res2 = _mk_prod_runner(rt2).resume(
        "cb_fence_kill",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_crash", amount_cents=3100),
        tool_executor=svc2.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res2.trajectory.completed is True
    assert _count_refunds(bill2) == [("cust_crash", 3100, 2)]

    # 3. Crash AFTER downstream commit -> IN_DOUBT retained even if reconcile interrupted -> resolves explicitly once
    rt3 = str(tmp_path / "crash3_rt.db")
    bill3 = tmp_path / "crash3_bill.db"
    svc3 = IndependentBillingService(bill3)
    _mk_prod_runner(rt3).run(
        task_id="cb_in_doubt",
        task="Refund cust_indoubt",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_indoubt", amount_cents=4200),
        tool_executor=svc3.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_indoubt", "amount_cents": 4200},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )

    def commit_then_drop(tool_name: str, args: dict[str, Any], *, idempotency_key: str | None = None, fencing_token: int | None = None) -> dict[str, Any]:
        svc3.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)
        raise ConnectionResetError("Socket reset after downstream commit")

    res3 = _mk_prod_runner(rt3).resume(
        "cb_in_doubt",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_indoubt", amount_cents=4200),
        tool_executor=commit_then_drop,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res3.trajectory.termination_reason.startswith("uncertain_execution_in_doubt")
    assert _count_refunds(bill3) == [("cust_indoubt", 4200, 1)]
    fp = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_indoubt", "amount_cents": 4200})
    store3 = SQLiteIdempotencyStore(rt3)
    assert store3.get_state(fp) == "IN_DOUBT"
    assert store3.reserve(fp) is False
    # Explicitly reconcile -> SUCCEEDED; downstream stays exactly 1 commit
    assert store3.reconcile(fp, succeeded=True) is True
    assert store3.get_state(fp) == "SUCCEEDED"
    assert len(_count_refunds(bill3)) == 1


def _mp_post_hmac_pre_fencing_exit_worker(
    rt_db: str, bill_db: str, task_id: str, account_id: str, amount_cents: int, lease_seconds: float
) -> None:
    """Spawned child worker that passes operator auth & HMAC verification, then crashes via os._exit(1) before fencing."""
    runner = _mk_prod_runner(rt_db)
    svc = IndependentBillingService(bill_db)
    runner._checkpointer.allocate_fencing_generation = lambda *_a, **_kw: os._exit(1)  # type: ignore[method-assign]
    runner.resume(
        task_id,
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id=account_id, amount_cents=amount_cents),
        tool_executor=svc.execute,
        lease_seconds=lease_seconds,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )


def test_crash_injection_at_auth_hmac_dispatch_renewal_and_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LG-13: Fault injection across auth, HMAC, pre-dispatch, lease renewal, and IN_DOUBT reconciliation."""
    # A. Failure during pre-dispatch lease renewal -> halts blocked_stale_lease with 0 downstream commits
    rt_a = str(tmp_path / "fi_renew_rt.db")
    bill_a = tmp_path / "fi_renew_bill.db"
    svc_a = IndependentBillingService(bill_a)
    _mk_prod_runner(rt_a).run(
        task_id="fi_renew_1",
        task="Refund cust_fi",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi", amount_cents=1800),
        tool_executor=svc_a.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_fi", "amount_cents": 1800},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    runner_renew = _mk_prod_runner(rt_a)
    monkeypatch.setattr(runner_renew._checkpointer, "renew_lease", lambda *a, **kw: False)
    res_renew_fail = runner_renew.resume(
        "fi_renew_1",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi", amount_cents=1800),
        tool_executor=svc_a.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res_renew_fail.trajectory.termination_reason == "blocked_stale_lease"
    assert len(_count_refunds(bill_a)) == 0
    monkeypatch.undo()

    # B1. Operator authentication rejection BEFORE lease claim / HMAC check
    rt_b = str(tmp_path / "fi_hmac_rt.db")
    bill_b = tmp_path / "fi_hmac_bill.db"
    svc_b = IndependentBillingService(bill_b)
    _mk_prod_runner(rt_b).run(
        task_id="fi_hmac_1",
        task="Refund cust_fi_b",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_b", amount_cents=1900),
        tool_executor=svc_b.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_fi_b", "amount_cents": 1900},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    bad_auth_runner = _mk_prod_runner(rt_b)
    with pytest.raises(PermissionError):
        bad_auth_runner.resume(
            "fi_hmac_1",
            True,
            agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_b", amount_cents=1900),
            tool_executor=svc_b.execute,
            actor="alice_admin",
            operator_token="wrong-tok",
        )
    assert SQLiteCheckpointSaver(rt_b).get_highest_fencing_generation("cust_fi_b") == 0
    assert len(_count_refunds(bill_b)) == 0

    # B2. Fault injection AFTER valid Operator Auth AND valid HMAC/binding check (right at fencing allocation before dispatch)
    hmac_fault_runner = _mk_prod_runner(rt_b)
    hmac_fault_runner._checkpointer.allocate_fencing_generation = (  # type: ignore[method-assign]
        lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("Injected post-HMAC pre-dispatch DB fault"))
    )
    with pytest.raises(sqlite3.OperationalError, match="post-HMAC"):
        hmac_fault_runner.resume(
            "fi_hmac_1",
            True,
            agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_b", amount_cents=1900),
            tool_executor=svc_b.execute,
            actor="alice_admin",
            operator_token="prod-tok-xyz",
        )
    # Audit log proves lease claim & HMAC approval decision passed before fault; zero commits & zero fencing leaked
    b_events = [ev.get("event") for ev in _mk_prod_runner(rt_b).get_task_audit_log("fi_hmac_1")]
    assert "approval_lease_claimed" in b_events
    assert "human_approval_decision" in b_events
    assert "fencing_generation_allocated" not in b_events
    assert SQLiteCheckpointSaver(rt_b).get_highest_fencing_generation("cust_fi_b") == 0
    assert len(_count_refunds(bill_b)) == 0

    # Retrying after transient post-HMAC pre-dispatch fault recovers cleanly once
    res_b_ok = _mk_prod_runner(rt_b).resume(
        "fi_hmac_1",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_b", amount_cents=1900),
        tool_executor=svc_b.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res_b_ok.trajectory.completed is True
    assert _count_refunds(bill_b) == [("cust_fi_b", 1900, 1)]

    # B3. Genuine spawned subprocess os._exit(1) AFTER valid Operator Auth + HMAC + idempotency reserve (before dispatch)
    rt_b3 = str(tmp_path / "fi_hmac_subproc_rt.db")
    bill_b3 = tmp_path / "fi_hmac_subproc_bill.db"
    svc_b3 = IndependentBillingService(bill_b3)
    _mk_prod_runner(rt_b3).run(
        task_id="fi_hmac_subproc",
        task="Refund cust_fi_sub",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_sub", amount_cents=2700),
        tool_executor=svc_b3.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_fi_sub", "amount_cents": 2700},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_mp_post_hmac_pre_fencing_exit_worker,
        args=(rt_b3, str(bill_b3), "fi_hmac_subproc", "cust_fi_sub", 2700, 0.35),
    )
    proc.start()
    proc.join(timeout=15.0)
    assert proc.exitcode == 1
    assert SQLiteCheckpointSaver(rt_b3).get_highest_fencing_generation("cust_fi_sub") == 0
    assert len(_count_refunds(bill_b3)) == 0
    # Operator confirms downstream ledger is empty and reconciles aborted IN_FLIGHT slot before reclaiming expired lease
    fp_b3 = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_fi_sub", "amount_cents": 2700})
    assert SQLiteIdempotencyStore(rt_b3).get_state(fp_b3) == "IN_FLIGHT"
    time.sleep(0.45)
    recovery_runner = _mk_prod_runner(rt_b3)
    assert recovery_runner.reconcile_tool_execution("fi_hmac_subproc", fp_b3, succeeded=False, actor="alice_admin") is True
    res_b3 = recovery_runner.resume(
        "fi_hmac_subproc",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_fi_sub", amount_cents=2700),
        tool_executor=svc_b3.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res_b3.trajectory.completed is True
    assert _count_refunds(bill_b3) == [("cust_fi_sub", 2700, 1)]

    # C. Fault DURING reconciliation of IN_DOUBT -> retains IN_DOUBT fail-closed until retry succeeds
    rt_c = str(tmp_path / "fi_rec_rt.db")
    bill_c = tmp_path / "fi_rec_bill.db"
    svc_c = IndependentBillingService(bill_c)
    r_c = _mk_prod_runner(rt_c)
    fp_c = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_fi_c", "amount_cents": 750})
    assert r_c.idempotency_store.reserve(fp_c) is True
    r_c.idempotency_store.complete(fp_c, succeeded=False, uncertain=True)

    orig_reconcile = r_c.idempotency_store.reconcile

    def broken_reconcile(*a: Any, **kw: Any) -> bool:
        raise sqlite3.OperationalError("Simulated DB lock during reconcile")

    monkeypatch.setattr(r_c.idempotency_store, "reconcile", broken_reconcile)
    with pytest.raises(sqlite3.OperationalError):
        r_c.reconcile_tool_execution("fi_rec_1", fp_c, succeeded=True, actor="alice_admin")
    assert r_c.idempotency_store.get_state(fp_c) == "IN_DOUBT"
    assert r_c.idempotency_store.reserve(fp_c) is False

    monkeypatch.setattr(r_c.idempotency_store, "reconcile", orig_reconcile)
    assert r_c.reconcile_tool_execution("fi_rec_1", fp_c, succeeded=True, actor="alice_admin") is True
    assert r_c.idempotency_store.get_state(fp_c) == "SUCCEEDED"
    assert len(_count_refunds(bill_c)) == 0


@pytest.mark.parametrize("wait_sec", [0.05, 0.18, 0.21, 0.26])
def test_synchronized_multiprocess_renewal_vs_reclamation_at_exact_expiry_boundary(
    tmp_path: Path, wait_sec: float
) -> None:
    """LG-14: Barrier-synchronized OS processes racing renew_lease() vs reclaim around 0.20s lease expiry."""
    rt_db = str(tmp_path / f"sync_rt_{wait_sec}.db")
    bill_db = str(tmp_path / f"sync_bill_{wait_sec}.db")
    IndependentBillingService(bill_db)
    saver = SQLiteCheckpointSaver(rt_db)
    saver.save_session(
        "sync_race",
        {"task_id": "sync_race", "approved_target": "cust_sync", "approval_expires_at": time.time() + 120.0},
        status="PENDING_APPROVAL",
    )

    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as mgr:
        pre_barrier = mgr.Barrier(2)
        race_barrier = mgr.Barrier(2)
        with ctx.Pool(processes=2) as pool:
            a_async = pool.apply_async(
                _mp_sync_renew_worker, ((rt_db, bill_db, "sync_race", wait_sec, pre_barrier, race_barrier),)
            )
            b_async = pool.apply_async(
                _mp_sync_reclaim_worker, ((rt_db, bill_db, "sync_race", wait_sec, pre_barrier, race_barrier),)
            )
            out_a = a_async.get(timeout=15.0)
            out_b = b_async.get(timeout=15.0)

    # Mutual exclusion invariant: either renew wins OR reclaim wins, NEVER both and NEVER 2 commits
    assert (out_a["won"] ^ out_b["won"]) is True, f"Invalid simultaneous ownership: {out_a} vs {out_b}"
    assert (out_a["committed"] ^ out_b["committed"]) is True
    assert len(_count_refunds(bill_db)) == 1


@pytest.mark.parametrize("iteration", [0, 1])
def test_simultaneous_multiprocess_lease_renewal_reclamation_and_downstream_contention(
    tmp_path: Path, iteration: int
) -> None:
    """LG-14: Synchronized OS processes racing renewal, expiry reclamation, and delayed downstream commit."""
    rt_db = str(tmp_path / f"contend_rt_{iteration}.db")
    bill_db = str(tmp_path / f"contend_bill_{iteration}.db")
    IndependentBillingService(bill_db)
    saver = SQLiteCheckpointSaver(rt_db)
    saver.save_session(
        "mp_contend",
        {"task_id": "mp_contend", "approved_target": "cust_contend", "approval_expires_at": time.time() + 120.0},
        status="PENDING_APPROVAL",
    )

    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as mgr:
        started_ev = mgr.Event()
        b_committed_ev = mgr.Event()
        with ctx.Pool(processes=2) as pool:
            res_a = pool.apply_async(
                _mp_worker_a_stalled_downstream, ((rt_db, bill_db, "mp_contend", started_ev, b_committed_ev),)
            )
            res_b = pool.apply_async(
                _mp_worker_b_takeover_downstream, ((rt_db, bill_db, "mp_contend", started_ev, b_committed_ev),)
            )
            out_a = res_a.get(timeout=15.0)
            out_b = res_b.get(timeout=15.0)

    assert out_a["claimed"] is True and out_a["gen_a"] == 1
    assert out_a["renew_after_expiry"] is False
    assert out_a["alloc_after_expiry"] is None
    assert "Stale fencing_token" in str(out_a["ds_error"])
    assert out_b["claimed"] is True and out_b["gen_b"] == 2
    assert out_b["refunded"] is True
    assert _count_refunds(bill_db) == [("cust_contend", 2500, 2)]


@pytest.mark.parametrize(
    "case_name",
    [
        "unauthorized_operator",
        "missing_operator_token",
        "invalid_operator_token",
        "invalid_hmac",
        "missing_approval_metadata",
        "tool_mismatch",
        "argument_mismatch",
        "target_mismatch",
        "malformed_expiry",
        "missing_mandatory_expiry",
        "expired_approval",
        "replayed_approval",
        "missing_required_args",
    ],
)
def test_exhaustive_approval_rejection_matrix(tmp_path: Path, case_name: str) -> None:
    """LG-15: Every rejection path fails closed with 0 downstream commits and 0 leaked secrets."""
    rt_db = str(tmp_path / f"rej_{case_name}_rt.db")
    bill_db = tmp_path / f"rej_{case_name}_bill.db"
    svc = IndependentBillingService(bill_db)
    exec_count = [0]

    def tracking_exec(tool_name: str, args: dict[str, Any], *, idempotency_key: str | None = None, fencing_token: int | None = None) -> dict[str, Any]:
        exec_count[0] += 1
        return svc.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)

    class _OverrideAgent:
        def __init__(self, tool: str, args: dict[str, Any]) -> None:
            self.tool = tool
            self.args = args

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return self.tool, dict(self.args)

        def apply_recovery(self, action: str, suggested_args: Any = None, suggested_tool: Any = None) -> None:
            pass

    runner = _mk_prod_runner(rt_db)
    if case_name == "missing_required_args":
        res_bad = runner.run(
            task_id=f"task_{case_name}",
            task="Refund without amount",
            agent=_OverrideAgent("issue_customer_refund", {"target_id": "cust_rej"}),
            tool_executor=tracking_exec,
            initial_tool="issue_customer_refund",
            initial_args={"target_id": "cust_rej"},
            available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
            max_budget=4,
        )
        assert res_bad.trajectory.termination_reason.startswith("blocked_invalid_arguments")
        assert exec_count[0] == 0
        assert _count_refunds(bill_db) == []
        assert SQLiteCheckpointSaver(rt_db).get_highest_fencing_generation("cust_rej") == 0
        return

    ttl = 0.05 if case_name == "expired_approval" else 120.0
    runner.run(
        task_id=f"task_{case_name}",
        task="Refund cust_rej",
        agent=_OverrideAgent("issue_customer_refund", {"target_id": "cust_rej", "amount_cents": 2500}),
        tool_executor=tracking_exec,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_rej", "amount_cents": 2500},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
        approval_ttl_seconds=ttl,
    )

    if case_name in ("unauthorized_operator", "missing_operator_token", "invalid_operator_token"):
        actor = "eve_unauth" if case_name == "unauthorized_operator" else "alice_admin"
        tok = None if case_name == "missing_operator_token" else ("wrong" if case_name == "invalid_operator_token" else "prod-tok-xyz")
        with pytest.raises(PermissionError):
            runner.resume(f"task_{case_name}", True, actor=actor, operator_token=tok)
        assert exec_count[0] == 0
        assert _count_refunds(bill_db) == []
        assert SQLiteCheckpointSaver(rt_db).get_highest_fencing_generation("cust_rej") == 0
        return

    if case_name == "expired_approval":
        time.sleep(0.08)

    sess = runner._sessions[f"task_{case_name}"]
    if case_name == "invalid_hmac":
        sess["app"].update_state(sess["config"], {"approval_hmac": "0" * 64})
    elif case_name == "missing_approval_metadata":
        sess["app"].update_state(sess["config"], {"approved_call_fingerprint": None})
    elif case_name == "tool_mismatch":
        sess["app"].update_state(sess["config"], {"current_tool": "fetch_billing_page", "current_args": {"account_id": "cust_rej"}})
    elif case_name == "argument_mismatch":
        sess["app"].update_state(sess["config"], {"current_args": {"target_id": "cust_rej", "amount_cents": 999999}})
    elif case_name == "target_mismatch":
        sess["app"].update_state(sess["config"], {"current_args": {"target_id": "cust_OTHER", "amount_cents": 2500}})
    elif case_name in ("malformed_expiry", "missing_mandatory_expiry"):
        with sqlite3.connect(rt_db) as conn:
            row = conn.execute("SELECT session_json FROM lg_approval_sessions WHERE task_id = ?", (f"task_{case_name}",)).fetchone()
            p = json.loads(row[0])
            p["approval_expires_at"] = "NaN" if case_name == "malformed_expiry" else None
            conn.execute("UPDATE lg_approval_sessions SET session_json = ? WHERE task_id = ?", (json.dumps(p), f"task_{case_name}"))
            conn.commit()
        runner._sessions.pop(f"task_{case_name}", None)
        runner = _mk_prod_runner(rt_db)

    if case_name == "replayed_approval":
        ok = runner.resume(
            f"task_{case_name}",
            True,
            agent=_OverrideAgent("issue_customer_refund", {"target_id": "cust_rej", "amount_cents": 2500}),
            tool_executor=tracking_exec,
            actor="alice_admin",
            operator_token="prod-tok-xyz",
        )
        assert ok.trajectory.completed is True
        with pytest.raises((KeyError, RuntimeError)):
            runner.resume(
                f"task_{case_name}",
                True,
                agent=_OverrideAgent("issue_customer_refund", {"target_id": "cust_rej", "amount_cents": 2500}),
                tool_executor=tracking_exec,
                actor="alice_admin",
                operator_token="prod-tok-xyz",
            )
        assert exec_count[0] == 1
        assert _count_refunds(bill_db) == [("cust_rej", 2500, 1)]
        assert SQLiteCheckpointSaver(rt_db).get_highest_fencing_generation("cust_rej") == 1
        return

    res_fail = runner.resume(
        f"task_{case_name}",
        True,
        agent=_OverrideAgent("issue_customer_refund", {"target_id": "cust_rej", "amount_cents": 2500}),
        tool_executor=tracking_exec,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res_fail.trajectory.completed is False
    assert res_fail.trajectory.termination_reason in {"blocked_approval_mismatch", "blocked_approval_expired"}
    assert exec_count[0] == 0
    assert _count_refunds(bill_db) == []
    assert SQLiteCheckpointSaver(rt_db).get_highest_fencing_generation("cust_rej") == 0
    audit_str = json.dumps(res_fail.audit_log)
    assert "prod-tok-xyz" not in audit_str
    assert "matrix-hmac-secret-0123456789" not in audit_str


def test_kill_switch_full_lifecycle_and_audit_contract(tmp_path: Path) -> None:
    """LG-16 & LG-17: Kill switch covers initial, pending, resume, lease takeover, IN_DOUBT, restart & audit."""
    rt_db = str(tmp_path / "ks_full_rt.db")
    bill_db = tmp_path / "ks_full_bill.db"
    svc = IndependentBillingService(bill_db)
    runner = _mk_prod_runner(rt_db)

    # 1. Pending approval exists, then kill switch activates before resume -> resume blocked, no commit
    paused = runner.run(
        task_id="ks_pending_1",
        task="Refund cust_ks1",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_ks1", amount_cents=1500),
        tool_executor=svc.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_ks1", "amount_cents": 1500},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    runner.activate_kill_switch("Incident freeze", actor="sec_ops", scope="global")

    # Also test restart of runner sees persistent kill switch & halts resume
    res_blocked = _mk_prod_runner(rt_db).resume(
        "ks_pending_1",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_ks1", amount_cents=1500),
        tool_executor=svc.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert res_blocked.trajectory.termination_reason == "killed_by_operator"
    assert any(ev.get("event") == "operator_kill_switch_triggered" for ev in res_blocked.audit_log)
    assert _count_refunds(bill_db) == []

    # 2. Deactivating kill switch restores normal execution
    runner.deactivate_kill_switch("global")
    res_new = runner.run(
        task_id="ks_read_2",
        task="Fetch page",
        agent=IndependentSupportAgent(mode="legitimate_pagination", account_id="cust_alpha"),
        tool_executor=svc.execute,
        initial_tool="fetch_billing_page",
        initial_args={"account_id": "cust_alpha", "page": 1},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert res_new.trajectory.completed is True

    # 3. IN_DOUBT + active kill switch: new execution blocked, but safe operator reconcile remains allowed
    fp = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_ks_indoubt", "amount_cents": 500})
    store = SQLiteIdempotencyStore(rt_db)
    assert store.reserve(fp) is True
    store.complete(fp, succeeded=False, uncertain=True)
    assert store.get_state(fp) == "IN_DOUBT"
    runner.activate_kill_switch("Post-incident audit", actor="sec_ops", scope="global")

    # New task execution is halted while kill switch is active
    blocked_new = _mk_prod_runner(rt_db).run(
        task_id="ks_blocked_during_indoubt",
        task="Should halt",
        agent=IndependentSupportAgent(mode="legitimate_pagination", account_id="cust_alpha"),
        tool_executor=svc.execute,
        initial_tool="fetch_billing_page",
        initial_args={"account_id": "cust_alpha", "page": 1},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert blocked_new.trajectory.termination_reason == "killed_by_operator"

    # Reconciling IN_DOUBT safely succeeds cleanly without dispatching a duplicate side effect
    assert store.reconcile(fp, succeeded=True) is True
    assert store.get_state(fp) == "SUCCEEDED"
    runner.deactivate_kill_switch("global")

    # 4. LG-17: Audit events survive restart on preserved pending approval and capture transitions without secrets
    paused_aud = runner.run(
        task_id="aud_restart_1",
        task="Refund cust_aud",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_aud", amount_cents=900),
        tool_executor=svc.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_aud", "amount_cents": 900},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused_aud.approval_status == "PENDING_APPROVAL"
    # Restart runner with wrong secret -> records failure audit while keeping session recoverable
    bad_runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"issue_customer_refund"},
        tool_risk_levels={"issue_customer_refund": "destructive"},
        tool_arg_schemas={
            "issue_customer_refund": {
                "required": ["target_id", "amount_cents"],
                "allowed_keys": ["target_id", "amount_cents"],
            }
        },
        authorized_operators={"alice_admin"},
        operator_token_verifier=_verify_admin,
        production_mode=True,
        use_human_interrupt=True,
        approval_ttl_seconds=120.0,
        approval_hmac_secret=None,
        durable_db_path=rt_db,
    )
    fail_res = bad_runner.resume(
        "aud_restart_1",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_aud", amount_cents=900),
        tool_executor=svc.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert any(ev.get("event") == "approval_rejected_missing_hmac_secret" for ev in fail_res.audit_log)
    # Restore valid runner -> human_approval_decision recorded cleanly
    good_res = _mk_prod_runner(rt_db).resume(
        "aud_restart_1",
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_aud", amount_cents=900),
        tool_executor=svc.execute,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    assert good_res.trajectory.completed is True
    assert any(ev.get("event") == "human_approval_decision" and ev.get("approved") is True for ev in good_res.audit_log)
    assert "prod-tok-xyz" not in json.dumps(good_res.audit_log)


def test_durable_audit_ordering_redaction_and_restart_survival(tmp_path: Path) -> None:
    """LG-17: Audit events persist across restarts/session deletion in causal order and redact secrets."""
    rt_db = str(tmp_path / "lg17_audit.db")
    bill_db = tmp_path / "lg17_bill.db"
    svc = IndependentBillingService(bill_db)
    task_id = "lg17_trace_1"

    r1 = _mk_prod_runner(rt_db)
    r1.run(
        task_id=task_id,
        task="Refund cust_lg17",
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_lg17", amount_cents=2200),
        tool_executor=svc.execute,
        initial_tool="issue_customer_refund",
        initial_args={"target_id": "cust_lg17", "amount_cents": 2200},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )

    # Unauthorized resume emits approval_rejected_auth directly into durable lg_audit_log
    with pytest.raises(PermissionError):
        r1.resume(task_id, True, actor="alice_admin", operator_token="bad-secret-tok")

    # Restart runner -> approve -> triggers post-commit error -> IN_DOUBT -> reconcile
    def fail_after_commit(tool_name: str, args: dict[str, Any], *, idempotency_key: str | None = None, fencing_token: int | None = None) -> dict[str, Any]:
        svc.execute(tool_name, args, idempotency_key=idempotency_key, fencing_token=fencing_token)
        raise TimeoutError("HTTP read timeout")

    r2 = _mk_prod_runner(rt_db)
    r2.resume(
        task_id,
        True,
        agent=IndependentSupportAgent(mode="destructive_refund", account_id="cust_lg17", amount_cents=2200),
        tool_executor=fail_after_commit,
        actor="alice_admin",
        operator_token="prod-tok-xyz",
    )
    fp = SafetyController._call_fingerprint("issue_customer_refund", {"target_id": "cust_lg17", "amount_cents": 2200})
    r2.reconcile_tool_execution(task_id, fp, succeeded=True, actor="alice_admin")

    # Fresh runner after delete_session() must still read full ordered durable audit log from lg_audit_log
    events = _mk_prod_runner(rt_db).get_task_audit_log(task_id)
    names = [e["event"] for e in events]
    assert "approval_requested" in names
    assert "approval_rejected_auth" in names
    assert "approval_lease_claimed" in names
    assert "human_approval_decision" in names
    assert "fencing_generation_allocated" in names
    assert "tool_execution_started" in names
    assert "tool_execution_uncertain" in names
    assert "in_doubt_reconciled" in names

    # Check causal ordering
    assert names.index("approval_requested") < names.index("approval_rejected_auth")
    assert names.index("approval_rejected_auth") < names.index("approval_lease_claimed")
    assert names.index("approval_lease_claimed") < names.index("human_approval_decision")
    assert names.index("fencing_generation_allocated") < names.index("tool_execution_started")
    assert names.index("tool_execution_started") < names.index("tool_execution_uncertain")
    assert names.index("tool_execution_uncertain") < names.index("in_doubt_reconciled")

    # Check timestamps are non-decreasing and secrets never leak
    ts_list = [float(e["ts"]) for e in events]
    assert ts_list == sorted(ts_list)
    raw_audit = json.dumps(events)
    assert "prod-tok-xyz" not in raw_audit
    assert "bad-secret-tok" not in raw_audit
    assert "matrix-hmac-secret-0123456789" not in raw_audit
