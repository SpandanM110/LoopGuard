"""Streamlit demonstration dashboard for LoopGuard (policy comparison, HITL approval, kill switch, and benchmarks)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from loopguard.adapters.durable_checkpoint import SQLiteCheckpointSaver
from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.controller.recovery import SafetyController, SQLiteIdempotencyStore
from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario

st.set_page_config(
    page_title="LoopGuard — Adaptive Runtime Recovery",
    layout="wide",
)

DEMO_PRESETS: dict[str, dict[str, str]] = {
    "Demo A: Stuck Loop": {
        "family": "repeated_identical_calls",
        "claim": "Unprotected stalls; both Rule-Based and Outcome-Supervised recover via RETRY_MODIFIED.",
    },
    "Demo B: Legitimate Pagination": {
        "family": "legitimate_pagination",
        "claim": "Proves LoopGuard does NOT interrupt repeated calls when task progress is positive.",
    },
    "Demo C: Cascading Failure (Rules Fail, Adaptive Wins)": {
        "family": "multi_tool_cascading_failure",
        "claim": "Primary & secondary tools fail: Rule-Based hits STOP, while Outcome-Supervised REPLANs and completes.",
    },
    "Demo D: Polling State (Rules False-Stop, Adaptive Wins)": {
        "family": "polling_changing_state",
        "claim": "Identical poll args with changing backend state: Rule-Based falsely intervenes; Outcome-Supervised continues.",
    },
    "Custom Scenario": {
        "family": "",
        "claim": "Compare Unprotected, Rule-Based, and Outcome-Supervised Adaptive on any of the 12 scenario families.",
    },
}


class _DemoDestructiveAgent:
    """Deterministic demo agent for the interactive HITL approval & kill-switch workflow."""

    def next_call(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "execute_sensitive_action", {"target_id": state.get("current_args", {}).get("target_id", "acc_demo_42")}

    def apply_recovery(
        self,
        action: str,
        suggested_args: dict[str, Any] | None = None,
        suggested_tool: str | None = None,
    ) -> None:
        pass


def _demo_destructive_executor(
    tool_name: str,
    args: dict[str, Any],
    *,
    idempotency_key: str | None = None,
    fencing_token: int | None = None,
) -> dict[str, Any]:
    return {
        "observation": {
            "executed": True,
            "target_id": args.get("target_id"),
            "idempotency_key": idempotency_key,
            "fencing_token": fencing_token,
        },
        "progress_delta": 1.0,
        "task_completed": True,
        "risk_level": "destructive",
    }


def _init_session_state() -> None:
    if "hitl_db_path" not in st.session_state:
        tmp_dir = Path(tempfile.gettempdir()) / "loopguard_dashboard"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        st.session_state.hitl_db_path = str(tmp_dir / "hitl_demo.db")
    if "hitl_task_counter" not in st.session_state:
        st.session_state.hitl_task_counter = 1
    if "hitl_active_task_id" not in st.session_state:
        st.session_state.hitl_active_task_id = None
    if "hitl_last_result" not in st.session_state:
        st.session_state.hitl_last_result = None


_init_session_state()


@st.cache_resource
def _get_outcome_policy() -> LearnedModelPolicy:
    return LearnedModelPolicy(ROOT_DIR / "models" / "loopguard_policy_v1.joblib")


@st.cache_data
def _load_json(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _run_three_way(family: str, seed: int) -> dict[str, Any]:
    scenario = generate_scenario(family, seed=seed)
    unprot = LoopGuardLangGraphRunner(policy=None).run_scenario(scenario)
    rule = LoopGuardLangGraphRunner(policy=RuleBasedPolicy()).run_scenario(scenario)
    adaptive = LoopGuardLangGraphRunner(policy=_get_outcome_policy()).run_scenario(scenario)

    extractor = FeatureExtractor()
    adaptive_feats = extractor.extract(
        adaptive.trajectory,
        intervention_count=len(adaptive.trajectory.interventions),
    )
    return {
        "scenario": scenario,
        "unprotected": unprot,
        "rule_based": rule,
        "adaptive": adaptive,
        "features": adaptive_feats,
    }


st.title("LoopGuard: Adaptive Runtime Recovery & Safety")
st.caption(
    "Unauthenticated single-host demonstration console (isolated sandbox DB; cannot bypass protected `/api/v1/*` API auth). "
    "Bind to `127.0.0.1:8501` or place behind an authenticated TLS reverse proxy."
)

view = st.segmented_control(
    "Workspace view",
    options=[
        "Live 3-Policy Comparison",
        "Approval Queue, Kill Switch & Durable State",
        "Benchmarks & Generalization",
    ],
    default="Live 3-Policy Comparison",
    key="workspace_view",
)
if view is None:
    view = "Live 3-Policy Comparison"

if view == "Live 3-Policy Comparison":
    with st.container(border=True):
        c_left, c_right = st.columns([3, 1], vertical_alignment="bottom")
        with c_left:
            preset = st.segmented_control(
                "Choose scenario to compare",
                options=list(DEMO_PRESETS.keys()),
                default="Demo C: Cascading Failure (Rules Fail, Adaptive Wins)",
                key="demo_preset",
            )
            if preset is None:
                preset = "Demo C: Cascading Failure (Rules Fail, Adaptive Wins)"
        with c_right:
            seed = st.number_input("Scenario seed", min_value=0, max_value=999, value=100, step=1, key="demo_seed")

        if preset == "Custom Scenario":
            family = st.selectbox("Scenario family", list(SCENARIO_FAMILIES), key="custom_family")
        else:
            family = DEMO_PRESETS[preset]["family"]

        st.caption(f"**What this test demonstrates:** {DEMO_PRESETS[preset]['claim']}")

    bundle = _run_three_way(family, int(seed))
    unprot = bundle["unprotected"]
    rule = bundle["rule_based"]
    adaptive = bundle["adaptive"]
    feats = bundle["features"]
    scenario = bundle["scenario"]
    policy_obj = _get_outcome_policy()

    if adaptive.trajectory.completed and not rule.trajectory.completed:
        st.success(
            f"Both Unprotected and Rule-Based failed (`{rule.trajectory.termination_reason}`), "
            f"while **Outcome-Supervised Adaptive (v{policy_obj.model_version})** recovered via "
            f"`{', '.join(iv['action'] for iv in adaptive.trajectory.interventions)}` and completed the task.",
            title="Adaptive Advantage Demonstrated",
            icon=":material/auto_awesome:",
        )
    elif scenario.is_legitimate_repetition and adaptive.false_interventions == 0 and rule.false_interventions > 0:
        st.success(
            f"Rule-Based falsely intervened **{rule.false_interventions} time(s)** on legitimate polling, "
            "whereas **Outcome-Supervised Adaptive** recognized changing backend state and finished with **0 false interventions**.",
            title="Adaptive Advantage: Zero False Interventions",
            icon=":material/verified:",
        )
    elif adaptive.trajectory.completed and adaptive.false_interventions == 0:
        saved = max(0, unprot.wasted_calls - adaptive.wasted_calls)
        st.info(
            f"Outcome-Supervised Adaptive (v{policy_obj.model_version}) completed the task in {len(adaptive.trajectory.events)} calls "
            f"(saving {saved} wasted calls vs. Unprotected, 0 false interventions).",
            title="Execution Summary",
            icon=":material/check_circle:",
        )

    st.subheader("1. Three-policy comparison (same task, same budget)")
    cols = st.columns(3)
    panels = [
        ("Unprotected Agent", unprot),
        ("Rule-Based LoopGuard", rule),
        (f"Outcome-Supervised Adaptive (v{policy_obj.model_version})", adaptive),
    ]

    for col, (label, res) in zip(cols, panels, strict=True):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {label}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Completed", "Yes" if res.trajectory.completed else "No")
                m2.metric("Calls", f"{len(res.trajectory.events)}/{scenario.max_budget}")
                m3.metric("Wasted", res.wasted_calls)
                if res.trajectory.termination_reason:
                    st.caption(f"Termination reason: `{res.trajectory.termination_reason}`")

                rows = [
                    {
                        "Step": ev.step,
                        "Tool": ev.tool_name,
                        "Progress": ev.progress_delta,
                        "Error": ev.error or "-",
                    }
                    for ev in res.trajectory.events
                ]
                st.dataframe(
                    pd.DataFrame(rows),
                    width="stretch",
                    hide_index=True,
                    alt=f"Execution steps and errors for {label}",
                )

                if res.trajectory.interventions:
                    iv_df = pd.DataFrame(res.trajectory.interventions)[["step", "action", "confidence", "reason"]]
                    st.dataframe(
                        iv_df,
                        width="stretch",
                        hide_index=True,
                        alt=f"Policy interventions and explanations for {label}",
                    )

    st.subheader("2. Progress evaluation over time & extracted signals")
    prog_df = pd.DataFrame(
        {
            "Step": [ev.step for ev in adaptive.trajectory.events],
            "Progress delta": [ev.progress_delta for ev in adaptive.trajectory.events],
            "Cumulative progress": pd.Series([ev.progress_delta for ev in adaptive.trajectory.events]).cumsum(),
        }
    )
    if not prog_df.empty:
        st.line_chart(
            prog_df.set_index("Step")[["Progress delta", "Cumulative progress"]],
            width="stretch",
            alt="Step-by-step progress delta and cumulative task progress under adaptive recovery",
        )

    sig_cols = st.columns(5)
    sig_cols[0].metric("Repeated identical calls", feats.repeated_action_count)
    sig_cols[1].metric("Same tool, new args", feats.same_tool_different_args_count)
    sig_cols[2].metric("Steps since progress", feats.steps_since_progress)
    sig_cols[3].metric("Consecutive errors", feats.consecutive_errors)
    sig_cols[4].metric("OOD fallback threshold", f"{policy_obj.confidence_threshold:.2f}")

elif view == "Approval Queue, Kill Switch & Durable State":
    db_path = st.session_state.hitl_db_path
    saver = SQLiteCheckpointSaver(db_path)
    idem_store = SQLiteIdempotencyStore(db_path)
    runner = LoopGuardLangGraphRunner(
        policy=RuleBasedPolicy(),
        approved_tools={"execute_sensitive_action"},
        use_human_interrupt=True,
        durable_db_path=db_path,
    )

    st.subheader("Operator Kill Switch & One-Click Destructive Demo")
    ks_col1, ks_col2, ks_col3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    active_ks = runner.get_active_kill_switch()
    with ks_col1:
        ks_reason = st.text_input("Kill switch reason", value="Emergency operator halt", key="ks_reason")
    with ks_col2:
        if active_ks:
            if st.button("Deactivate kill switch", icon=":material/play_arrow:", width="stretch", key="ks_deactivate_btn"):
                runner.deactivate_kill_switch(actor="dashboard_operator")
                st.rerun()
        else:
            if st.button("Activate kill switch", type="primary", icon=":material/emergency_home:", width="stretch", key="ks_activate_btn"):
                runner.activate_kill_switch(reason=ks_reason, actor="dashboard_operator")
                st.rerun()
    with ks_col3:
        target_id = st.text_input("Target ID", value="acc_demo_42", key="target_id_input")

    target_fp = runner.idempotency_store.get_state(
        SafetyController._call_fingerprint("execute_sensitive_action", {"target_id": target_id})
    )
    ds1, ds2, ds3 = st.columns(3)
    ds1.metric("Resource fencing generation", saver.get_highest_fencing_generation(target_id))
    ds2.metric("Target idempotency state", target_fp)
    ds3.metric("Kill switch status", "ACTIVE" if active_ks else "Inactive")

    if active_ks:
        st.error(
            f"Kill switch ACTIVE by `{active_ks['actor']}` — reason: `{active_ks['reason']}`",
            title="Execution Halted by Operator",
            icon=":material/block:",
        )

    if st.button("Launch reproducible destructive operation", icon=":material/rocket_launch:", key="launch_hitl_btn"):
        task_id = f"demo_hitl_{st.session_state.hitl_task_counter}"
        st.session_state.hitl_task_counter += 1
        res = runner.run(
            task_id=task_id,
            task=f"Delete sensitive account {target_id}",
            agent=_DemoDestructiveAgent(),
            tool_executor=_demo_destructive_executor,
            initial_tool="execute_sensitive_action",
            initial_args={"target_id": target_id},
            available_actions=["CONTINUE", "ASK_HUMAN", "STOP"],
            max_budget=4,
        )
        st.session_state.hitl_active_task_id = task_id
        st.session_state.hitl_last_result = {
            "task_id": task_id,
            "approval_status": res.approval_status,
            "termination_reason": res.trajectory.termination_reason,
            "completed": res.trajectory.completed,
            "events": len(res.trajectory.events),
            "audit_log": res.audit_log,
        }

    st.subheader("Durable Human Approval Queue (4-Stage Lifecycle)")
    active_tid = st.session_state.hitl_active_task_id
    pending = saver.load_session(active_tid) if active_tid else None
    if active_tid and pending:
        with st.container(border=True):
            exp_ts = pending.get("approval_expires_at")
            ttl_remaining = max(0.0, float(exp_ts) - time.time()) if exp_ts else None
            st.markdown(f"**Pending Task:** `{active_tid}` — {pending.get('task')}")
            s1, s2, s3 = st.columns(3)
            with s1:
                st.caption("1. Policy Recommendation")
                st.json({"action": "ASK_HUMAN", "reason": "Destructive tool intercepted before dispatch"})
            with s2:
                st.caption("2. Safety Controller Decision")
                st.json(
                    {
                        "authorized": True,
                        "risk_level": "destructive",
                        "pre_execution_blocked": True,
                        "fencing_generation": saver.get_fencing_generation(active_tid) or 0,
                    }
                )
            with s3:
                st.caption("3. Operator Approval Request (Bound Context)")
                st.json(
                    {
                        "tool": pending.get("approved_tool", "execute_sensitive_action"),
                        "target": pending.get("approved_target", target_id),
                        "fingerprint": pending.get("approved_call_fingerprint"),
                        "ttl_remaining_sec": round(ttl_remaining, 1) if ttl_remaining is not None else None,
                    }
                )
            a1, a2, a3, a4 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
            with a1:
                actor_name = st.text_input("Authenticated actor", value="alice_admin", key="actor_name_input")
            with a2:
                ttl_sec = st.number_input("Approval TTL override (s)", min_value=5, max_value=3600, value=300, key="ttl_override_input")
            with a3:
                if st.button("Approve & Resume", type="primary", icon=":material/check:", width="stretch", key="approve_resume_btn"):
                    fresh_runner = LoopGuardLangGraphRunner(
                        policy=RuleBasedPolicy(),
                        approved_tools={"execute_sensitive_action"},
                        use_human_interrupt=True,
                        durable_db_path=db_path,
                    )
                    res = fresh_runner.resume(
                        active_tid,
                        approved=True,
                        agent=_DemoDestructiveAgent(),
                        tool_executor=_demo_destructive_executor,
                        actor=actor_name,
                        approval_ttl_seconds=float(ttl_sec),
                    )
                    st.session_state.hitl_last_result = {
                        "task_id": active_tid,
                        "approval_status": res.approval_status,
                        "termination_reason": res.trajectory.termination_reason,
                        "completed": res.trajectory.completed,
                        "events": len(res.trajectory.events),
                        "last_observation": res.trajectory.events[-1].observation if res.trajectory.events else None,
                        "audit_log": res.audit_log,
                    }
                    st.rerun()
            with a4:
                if st.button("Reject", icon=":material/close:", width="stretch", key="reject_resume_btn"):
                    fresh_runner = LoopGuardLangGraphRunner(
                        policy=RuleBasedPolicy(),
                        approved_tools={"execute_sensitive_action"},
                        use_human_interrupt=True,
                        durable_db_path=db_path,
                    )
                    res = fresh_runner.resume(
                        active_tid,
                        approved=False,
                        agent=_DemoDestructiveAgent(),
                        tool_executor=_demo_destructive_executor,
                        actor=actor_name,
                    )
                    st.session_state.hitl_last_result = {
                        "task_id": active_tid,
                        "approval_status": res.approval_status,
                        "termination_reason": res.trajectory.termination_reason,
                        "completed": res.trajectory.completed,
                        "events": len(res.trajectory.events),
                        "last_observation": res.trajectory.events[-1].observation if res.trajectory.events else None,
                        "audit_log": res.audit_log,
                    }
                    st.rerun()
    else:
        st.info("No pending approval session. Click **Launch reproducible destructive operation** above to test durable HITL pause & resume.")

    if st.session_state.hitl_last_result:
        last = st.session_state.hitl_last_result
        st.subheader("4. External Execution Result, Idempotency & Safety Audit Log")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Approval status", last["approval_status"])
        m2.metric("Completed", "Yes" if last["completed"] else "No")
        m3.metric("Termination reason", last["termination_reason"] or "-")
        m4.metric("Executed steps", last["events"])
        if last.get("last_observation"):
            st.json(last["last_observation"])
        if last["audit_log"]:
            st.dataframe(
                pd.DataFrame(last["audit_log"]),
                width="stretch",
                hide_index=True,
                alt="Ordered security audit events for the executed operation",
            )
    if active_tid:
        persisted_audit = saver.get_audit_log(active_tid)
        if persisted_audit:
            st.caption(f"SQLite durable `lg_audit_log` rows for `{active_tid}` ({len(persisted_audit)} events)")
            st.dataframe(
                pd.DataFrame(persisted_audit),
                width="stretch",
                hide_index=True,
                alt="Persisted SQLite audit log records surviving restarts",
            )

else:
    bench_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_480_benchmark.json"))
    ablation_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_ablations.json"))
    lofo_data = _load_json(str(ROOT_DIR / "benchmarks/results/leave_one_family_out.json"))
    l2fo_data = _load_json(str(ROOT_DIR / "benchmarks/results/leave_family_out.json"))

    total_bench = bench_data.get("total_tasks", 480) if bench_data else 480
    total_fams = bench_data.get("scenario_families", 12) if bench_data else 12
    st.subheader(f"1. Aggregate benchmark across {total_fams} scenario families ({total_bench} tasks)")

    if bench_data:
        configs = bench_data["configurations"]
        comp_rows = [
            {
                "Configuration": name,
                "TCR (%)": m["task_completion_rate"],
                "RSR (%)": m["recovery_success_rate"],
                "Safe Stop (%)": m["safe_termination_rate"],
                "Wasted Calls": m["wasted_tool_calls"],
                "WCR (%)": m["wasted_call_reduction"] if m["wasted_call_reduction"] is not None else 0.0,
                "FIR (%)": m["false_intervention_rate"],
            }
            for name, m in configs.items()
        ]
        comp_df = pd.DataFrame(comp_rows)
        b1, b2 = st.columns([3, 2])
        with b1:
            st.dataframe(
                comp_df,
                width="stretch",
                hide_index=True,
                alt="Benchmark comparison of task completion, recovery success, and false interventions across 480 tasks",
            )
        with b2:
            st.bar_chart(
                comp_df.set_index("Configuration")[["TCR (%)", "RSR (%)", "WCR (%)"]],
                width="stretch",
                alt="Task completion, recovery success, and wasted call reduction rates by configuration",
            )
        paired = bench_data.get("paired_comparison_outcome_vs_rule")
        if paired:
            st.caption(
                f"Paired comparison (Outcome-Supervised vs Rule-Based): +{paired['paired_tcr_diff_pp']} pp TCR "
                f"({paired['only_outcome_supervised_pass']} only adaptive passes, {paired['only_rule_based_pass']} only rule passes)."
            )

    st.subheader("2. Cross-Family Generalization & Calibration (Honest Out-of-Distribution Results)")
    g1, g2 = st.columns(2)
    with g1:
        if lofo_data:
            num_acc = lofo_data.get("macro_lofo_numeric_only_accuracy")
            delta_str = f"+{(num_acc - lofo_data['macro_leave_one_family_out_accuracy']) * 100:.2f}% w/o TF-IDF" if num_acc else None
            cal = lofo_data.get("calibration_summary", {})
            id_ece = cal.get("in_distribution_test", {}).get("ece")
            ood_ece = cal.get("lofo_mean_ece", {}).get("full")
            st.metric(
                "Macro Leave-One-Family-Out (12 families)",
                f"{lofo_data['macro_leave_one_family_out_accuracy'] * 100:.2f}%",
                delta=delta_str,
            )
            if id_ece is not None and ood_ece is not None:
                st.caption(f"Expected Calibration Error (ECE): In-distribution = {id_ece:.4f} vs LOFO OOD mean = {ood_ece:.4f}")
            lofo_rows = [
                {
                    "Held-out family": fam,
                    "Full Acc": f"{s['accuracy'] * 100:.1f}%",
                    "Numeric-Only Acc": f"{s.get('numeric_only_accuracy', s['accuracy']) * 100:.1f}%",
                    "Mean conf": s["mean_confidence"],
                    "n": s["test_examples"],
                }
                for fam, s in lofo_data["per_family"].items()
            ]
            st.dataframe(
                pd.DataFrame(lofo_rows),
                width="stretch",
                hide_index=True,
                alt="Per-family leave-one-family-out accuracy and confidence scores",
            )
    with g2:
        if l2fo_data:
            st.metric(
                "Leave-Two-Families-Out (delayed_recovery + polling)",
                f"{l2fo_data['cross_family_accuracy'] * 100:.2f}% (0/82)",
            )
            st.warning(
                "When both `delayed_recovery_retry` and `polling_changing_state` are held out simultaneously, "
                "the training set has zero positive `CONTINUE` examples under repeated/erroring trajectories, "
                "causing 0/82 accuracy and overconfident OOD predictions. Deterministic `PolicyValidator` & `SafetyController` "
                "remain mandatory.",
                title="Why Cross-Family Generalization Fails Without Shared Failure Modes",
                icon=":material/science:",
            )

    if ablation_data:
        st.subheader("3. Ablation Studies")
        st.json(ablation_data["studies"])
