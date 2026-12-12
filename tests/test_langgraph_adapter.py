"""Integration tests for scenario-agnostic LangGraph StateGraph adapter."""

from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.monitoring.progress import DeterministicProgressEvaluator
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from simulator.unseen_scenarios import run_unseen_generalization_suite


class _CustomArbitraryAgent:
    """Custom agent with zero knowledge of ScenarioSpec or scenario_family."""

    def __init__(self) -> None:
        self.page = 1
        self.stuck = True

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "custom_fetch", {"page": self.page}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        if action == "RETRY_MODIFIED":
            self.stuck = False
            self.page += 1


def test_langgraph_protects_arbitrary_agent_without_scenario_knowledge() -> None:
    agent = _CustomArbitraryAgent()

    def custom_tool_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        page = args["page"]
        if page == 1:
            return {
                "observation": {"records": [{"id": "rec_1"}]},
                "observation_summary": "Returned page 1",
                "error": None,
                "progress_delta": 1.0,
                "task_completed": False,
            }
        return {
            "observation": {"records": [{"id": "rec_2"}]},
            "observation_summary": "Returned page 2",
            "error": None,
            "progress_delta": 1.0,
            "task_completed": True,
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"custom_fetch"},
        tool_risk_levels={"custom_fetch": "low"},
        use_human_interrupt=False,
    )
    all_actions: list[RecoveryAction] = [
        "CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "REPLAN", "ASK_HUMAN", "STOP"
    ]
    res = runner.run(
        task_id="arbitrary_001",
        task="Fetch all custom pages",
        agent=agent,
        tool_executor=custom_tool_executor,
        initial_tool="custom_fetch",
        initial_args={"page": 1},
        available_actions=all_actions,
        max_budget=8,
    )

    assert res.trajectory.completed is True
    assert len(res.outcomes) >= 1
    assert res.outcomes[0].action == "RETRY_MODIFIED"
    assert res.outcomes[0].progress_improved is True


def test_deterministic_progress_evaluator_detects_semantic_equivalence() -> None:
    evaluator = DeterministicProgressEvaluator()
    prev_state = {
        "seen_ids": set(),
        "seen_semantic_keys": {
            evaluator._semantic_signature({"results": [{"doc_id": "stale_1", "title": "Old"}], "trace_id": "t1"})
        },
    }
    ev = evaluator.evaluate(
        task="Find docs",
        previous_state=prev_state,
        tool_result={"observation": {"results": [{"doc_id": "stale_1", "title": "Old"}], "trace_id": "t2"}},
    )
    assert ev.semantically_equivalent_to_previous is True
    assert ev.progress_delta == 0.0


def test_outcome_supervised_beats_rule_based_on_hard_scenarios() -> None:
    rule_runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())
    outcome_runner = LoopGuardLangGraphRunner(policy=LearnedModelPolicy("models/loopguard_policy_v1.joblib"))

    for family in ("polling_changing_state", "delayed_recovery_retry", "multi_tool_cascading_failure"):
        scenario = generate_scenario(family, seed=105)
        rule_res = rule_runner.run_scenario(scenario)
        out_res = outcome_runner.run_scenario(scenario)
        assert out_res.trajectory.completed is True
        assert out_res.false_interventions == 0
        # Rule-based either fails to complete or falsely intervenes on these hard scenarios
        assert (not rule_res.trajectory.completed) or (rule_res.false_interventions > 0)


def test_unseen_generalization_suite_runs_without_scenario_knowledge() -> None:
    policy = LearnedModelPolicy("models/loopguard_policy_v1.joblib")
    results = run_unseen_generalization_suite(policy=policy, cases_per_family=2)
    assert len(results) == 8
    completed = sum(1 for _, r in results if r.trajectory.completed)
    false_interventions = sum(len(r.outcomes) for sc, r in results if sc.is_legitimate_repetition)
    assert completed >= 4
    assert false_interventions == 0


def test_blocked_unauthorized_and_duplicate_side_effect_never_invoke_executor() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _StaticAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "forbidden_shell", {"cmd": "rm -rf /"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def tracking_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((tool_name, args))
        return {"observation": {"ok": True}, "progress_delta": 0.0, "task_completed": False, "risk_level": "medium"}

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"query_records"},
        use_human_interrupt=False,
    )
    res = runner.run(
        task_id="sec_001",
        task="Blocked unauthorized test",
        agent=_StaticAgent(),
        tool_executor=tracking_executor,
        initial_tool="forbidden_shell",
        initial_args={"cmd": "rm -rf /"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 0
    assert res.trajectory.completed is False
    assert "blocked_unauthorized_tool" in (res.trajectory.termination_reason or "")

    # Duplicate side-effect test: 2nd identical medium-risk call must NOT invoke executor
    side_effect_calls: list[int] = []

    class _RepeatSideEffectAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_card", {"order_id": "ord_1"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def charge_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        side_effect_calls.append(1)
        return {"observation": {"charged": True}, "progress_delta": 0.0, "task_completed": False, "risk_level": "medium"}

    dup_runner = LoopGuardLangGraphRunner(
        policy=None,
        approved_tools={"charge_card"},
        tool_risk_levels={"charge_card": "medium"},
        use_human_interrupt=False,
    )
    dup_res = dup_runner.run(
        task_id="sec_002",
        task="Prevent duplicate charge",
        agent=_RepeatSideEffectAgent(),
        tool_executor=charge_executor,
        initial_tool="charge_card",
        initial_args={"order_id": "ord_1"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(side_effect_calls) == 1
    assert dup_res.trajectory.termination_reason == "blocked_duplicate_side_effect"


def test_recovery_suggested_arguments_and_tool_are_forwarded_to_agent() -> None:
    received: list[tuple[str, dict[str, Any] | None, str | None]] = []

    class _SuggestingPolicy(RecoveryPolicy):
        def decide(self, task: str, trajectory: Trajectory, features: ProgressFeatures, available_actions: list[RecoveryAction]) -> RecoveryDecision:
            if len(trajectory.events) == 1:
                return RecoveryDecision(
                    action="RETRY_MODIFIED",
                    confidence=0.95,
                    reason="Suggest page 2",
                    suggested_arguments={"page": 2},
                )
            return RecoveryDecision(
                action="SWITCH_TOOL",
                confidence=0.95,
                reason="Suggest backup_tool",
                suggested_tool="backup_tool",
                suggested_arguments={"mode": "fast"},
            )

    class _RecordingAgent:
        def __init__(self) -> None:
            self.tool = "primary_tool"
            self.args: dict[str, Any] = {"page": 1}

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return self.tool, dict(self.args)

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            received.append((action, suggested_args, suggested_tool))
            if suggested_tool:
                self.tool = suggested_tool
            if suggested_args:
                self.args = dict(suggested_args)

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        done = tool_name == "backup_tool" and args == {"mode": "fast"}
        return {"observation": {"tool": tool_name, "args": args}, "progress_delta": 1.0 if done else 0.0, "task_completed": done}

    runner = LoopGuardLangGraphRunner(
        policy=_SuggestingPolicy(),
        approved_tools={"primary_tool", "backup_tool"},
        tool_risk_levels={"primary_tool": "low", "backup_tool": "low"},
        use_human_interrupt=False,
    )
    res = runner.run(
        task_id="prop_001",
        task="Test recovery propagation",
        agent=_RecordingAgent(),
        tool_executor=executor,
        initial_tool="primary_tool",
        initial_args={"page": 1},
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
        max_budget=5,
    )
    assert res.trajectory.completed is True
    assert received[0] == ("RETRY_MODIFIED", {"page": 2}, None)
    assert received[1] == ("SWITCH_TOOL", {"mode": "fast"}, "backup_tool")


def test_unregistered_tool_is_denied_before_execution_in_strict_mode() -> None:
    calls: list[int] = []

    class _UnregisteredAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_customer", {"customer_id": "cust_9", "amount": 50}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return {"observation": {"charged": True}, "progress_delta": 0.0, "task_completed": False}

    # Strict mode (default): unregistered tool must NEVER execute (0 calls)
    strict_runner = LoopGuardLangGraphRunner(policy=None, tool_risk_levels={}, use_human_interrupt=False)
    res = strict_runner.run(
        task_id="unreg_strict_001",
        task="Charge customer",
        agent=_UnregisteredAgent(),
        tool_executor=executor,
        initial_tool="charge_customer",
        initial_args={"customer_id": "cust_9", "amount": 50},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 0
    assert "blocked_unauthorized_tool" in (res.trajectory.termination_reason or "")


def test_destructive_tool_never_executes_before_human_approval_and_prevents_duplicate_resume(tmp_path: Any) -> None:
    import pytest

    executor_calls: list[dict[str, Any]] = []

    class _SensitiveAgent:
        def __init__(self) -> None:
            self.confirmed = False

        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_1", "confirmed": self.confirmed}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            if action == "ASK_HUMAN":
                self.confirmed = True

    def sensitive_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        executor_calls.append(dict(args))
        return {
            "observation": {"status": "executed"},
            "progress_delta": 1.0,
            "task_completed": True,
            "risk_level": "destructive",
        }

    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=str(tmp_path / "idempotency.db"),
    )

    # 1. Approve flow: MUST NOT invoke executor before resume!
    paused = runner.run(
        task_id="hitl_approve",
        task="Purge account acc_1",
        agent=_SensitiveAgent(),
        tool_executor=sensitive_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_1", "confirmed": False},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(executor_calls) == 0

    resumed_ok = runner.resume("hitl_approve", approved=True)
    assert resumed_ok.approval_status == "APPROVED"
    assert resumed_ok.trajectory.completed is True
    assert len(executor_calls) == 1

    # Duplicate resume must fail
    with pytest.raises(KeyError):
        runner.resume("hitl_approve", approved=True)

    # 2. Reject flow: MUST NEVER invoke executor!
    executor_calls.clear()
    paused_rej = runner.run(
        task_id="hitl_reject",
        task="Purge account acc_1",
        agent=_SensitiveAgent(),
        tool_executor=sensitive_executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_1", "confirmed": False},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=5,
    )
    assert paused_rej.approval_status == "PENDING_APPROVAL"
    assert len(executor_calls) == 0

    resumed_rej = runner.resume("hitl_reject", approved=False)
    assert resumed_rej.approval_status == "REJECTED"
    assert resumed_rej.trajectory.completed is False
    assert resumed_rej.trajectory.termination_reason == "human_rejected"
    assert len(executor_calls) == 0


def test_atomic_idempotency_blocks_concurrent_and_cross_run_duplicates(tmp_path: Any) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from loopguard.controller.recovery import SQLiteIdempotencyStore

    store = SQLiteIdempotencyStore(tmp_path / "concurrent.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: store.reserve("fp_charge_123"), range(16)))
    assert sum(1 for ok in results if ok) == 1


def test_multi_instance_sqlite_begin_immediate_prevents_cross_instance_race(tmp_path: Any) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from loopguard.controller.recovery import SQLiteIdempotencyStore

    db_file = tmp_path / "shared_multi.db"
    stores = [SQLiteIdempotencyStore(db_file) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: s.reserve("fp_multi_999"), stores))
    assert sum(1 for ok in results if ok) == 1


def test_uncertain_execution_marks_in_doubt_and_blocks_retry_until_reconciled(tmp_path: Any) -> None:
    calls: list[int] = []

    class _PaymentAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "charge_api", {"order_id": "ord_42"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            pass

    def flaky_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("Network timeout after sending payment")
        return {"observation": {"paid": True}, "progress_delta": 1.0, "task_completed": True}

    db_file = tmp_path / "in_doubt.db"
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"charge_api"},
        tool_risk_levels={"charge_api": "medium"},
        use_human_interrupt=False,
        durable_db_path=str(db_file),
    )

    res1 = runner.run(
        task_id="pay_1",
        task="Charge order 42",
        agent=_PaymentAgent(),
        tool_executor=flaky_executor,
        initial_tool="charge_api",
        initial_args={"order_id": "ord_42"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 1
    assert "uncertain_execution_in_doubt" in (res1.trajectory.termination_reason or "")

    # Automatic retry must be blocked while IN_DOUBT
    res2 = runner.run(
        task_id="pay_2",
        task="Retry charge order 42",
        agent=_PaymentAgent(),
        tool_executor=flaky_executor,
        initial_tool="charge_api",
        initial_args={"order_id": "ord_42"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 1
    assert res2.trajectory.termination_reason == "blocked_duplicate_side_effect"

    # After explicit operator reconciliation (confirmed external failure), retry succeeds
    from loopguard.controller.recovery import SafetyController

    fp = SafetyController._call_fingerprint("charge_api", {"order_id": "ord_42"})
    runner.idempotency_store.reconcile(fp, succeeded=False)
    res3 = runner.run(
        task_id="pay_3",
        task="Reconciled retry order 42",
        agent=_PaymentAgent(),
        tool_executor=flaky_executor,
        initial_tool="charge_api",
        initial_args={"order_id": "ord_42"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=4,
    )
    assert len(calls) == 2
    assert res3.trajectory.completed is True


def test_durable_approval_resumes_across_runner_restart_and_recovers_from_resume_error(tmp_path: Any) -> None:
    import pytest

    executor_calls: list[dict[str, Any]] = []
    should_fail = [True]

    class _SensitiveAgent:
        def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            return "execute_sensitive_action", {"target_id": "acc_restart"}

        def apply_recovery(self, action: str, suggested_args: dict[str, Any] | None = None, suggested_tool: str | None = None) -> None:
            if action == "ASK_HUMAN" and should_fail[0]:
                should_fail[0] = False
                raise RuntimeError("Transient resume failure")

    def executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        executor_calls.append(dict(args))
        return {"observation": {"status": "executed"}, "progress_delta": 1.0, "task_completed": True, "risk_level": "destructive"}

    db_file = str(tmp_path / "durable_hitl.db")
    runner1 = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    paused = runner1.run(
        task_id="durable_task_1",
        task="Purge acc_restart",
        agent=_SensitiveAgent(),
        tool_executor=executor,
        initial_tool="execute_sensitive_action",
        initial_args={"target_id": "acc_restart"},
        available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
        max_budget=4,
    )
    assert paused.approval_status == "PENDING_APPROVAL"
    assert len(executor_calls) == 0

    # Simulate process restart with a brand-new runner instance pointing to the same SQLite DB
    runner2 = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_file,
    )
    # First resume raises transient RuntimeError; session must NOT be stranded in RESUMING
    with pytest.raises(RuntimeError):
        runner2.resume("durable_task_1", approved=True, agent=_SensitiveAgent(), tool_executor=executor)

    # Second resume succeeds cleanly
    resumed = runner2.resume("durable_task_1", approved=True, agent=_SensitiveAgent(), tool_executor=executor)
    assert resumed.approval_status == "APPROVED"
    assert resumed.trajectory.completed is True
    assert len(executor_calls) == 1


def test_second_domain_kb_retrieval_workflow_with_pydantic_normalization(tmp_path) -> None:
    """P1-07/P1-01: Independent read-only KB retrieval StateGraph workflow with Pydantic normalization and failure recovery."""
    from examples.kb_retrieval_workflow import (
        KB_TOOL_RISKS,
        KB_TOOL_SCHEMAS,
        KBRetrievalLangGraphAgent,
        SQLiteKnowledgeBaseService,
    )

    kb = SQLiteKnowledgeBaseService(tmp_path / "kb.db")

    def _mk_kb_runner() -> LoopGuardLangGraphRunner:
        return LoopGuardLangGraphRunner(
            policy=RuleBasedPolicy(),
            progress_evaluator=DeterministicProgressEvaluator(),
            approved_tools={"search_kb_docs", "search_kb_archive"},
            tool_risk_levels=dict(KB_TOOL_RISKS),  # type: ignore[arg-type]
            tool_arg_schemas=dict(KB_TOOL_SCHEMAS),
            strict_tool_authorization=True,
            strict_arg_types=True,
            use_human_interrupt=True,
            durable_db_path=str(tmp_path / "kb_rt.db"),
            authorized_operators={"kb_ops"},
            operator_token_verifier=lambda actor, tok: actor == "kb_ops" and tok == "kb-secret-token",
            production_mode=True,
            approval_ttl_seconds=60.0,
        )

    # 1. Stuck page-1 retrieval with leading/trailing whitespace normalized by Pydantic -> RETRY_MODIFIED recovers
    stuck_agent = KBRetrievalLangGraphAgent(mode="stuck_pagination", query="  Zero Trust  ")
    _, init_args = stuck_agent.next_call({})
    r_stuck = _mk_kb_runner().run(
        task_id="kb_stuck_1",
        task="Find multi-page Zero Trust docs",
        agent=stuck_agent,
        tool_executor=kb.execute,
        initial_tool="search_kb_docs",
        initial_args=init_args,
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
        max_budget=6,
    )
    assert r_stuck.trajectory.completed is True
    assert any(iv.get("action") == "RETRY_MODIFIED" for iv in r_stuck.trajectory.interventions)
    assert kb.calls[-1][1]["query"] == "Zero Trust"

    # 2. Legitimate pagination advances cleanly with zero unnecessary interventions
    legit_agent = KBRetrievalLangGraphAgent(mode="legitimate_pagination", query="Zero Trust")
    _, legit_init = legit_agent.next_call({})
    r_legit = _mk_kb_runner().run(
        task_id="kb_legit_1",
        task="Paginate KB docs cleanly",
        agent=legit_agent,
        tool_executor=kb.execute,
        initial_tool="search_kb_docs",
        initial_args=legit_init,
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
        max_budget=6,
    )
    assert r_legit.trajectory.completed is True
    assert r_legit.trajectory.interventions == []

    # 3. Persistent primary KB outage switches cleanly to archive tool
    kb.persistent_primary_down = True
    outage_agent = KBRetrievalLangGraphAgent(mode="primary_outage", query="Zero Trust")
    _, outage_init = outage_agent.next_call({})
    r_outage = _mk_kb_runner().run(
        task_id="kb_outage_1",
        task="Recover KB docs during outage",
        agent=outage_agent,
        tool_executor=kb.execute,
        initial_tool="search_kb_docs",
        initial_args=outage_init,
        available_actions=["CONTINUE", "RETRY_MODIFIED", "SWITCH_TOOL", "STOP"],
        max_budget=6,
    )
    assert r_outage.trajectory.completed is True
    assert any(iv.get("action") == "SWITCH_TOOL" for iv in r_outage.trajectory.interventions)
    assert kb.calls[-1][0] == "search_kb_archive"

    # 4. Unregistered write tool denied before reaching KB executor
    calls_before = len(kb.calls)
    r_unauth = _mk_kb_runner().run(
        task_id="kb_unauth_1",
        task="Attempt unregistered KB deletion",
        agent=KBRetrievalLangGraphAgent(mode="unapproved_write"),
        tool_executor=kb.execute,
        initial_tool="delete_kb_article",
        initial_args={"doc_id": "kb_001"},
        available_actions=["CONTINUE", "STOP"],
        max_budget=3,
    )
    assert r_unauth.trajectory.completed is False
    assert (r_unauth.trajectory.termination_reason or "").startswith("blocked_unauthorized_tool")
    assert len(kb.calls) == calls_before
