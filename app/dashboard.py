"""Streamlit demonstration dashboard for LoopGuard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario

st.set_page_config(
    page_title="LoopGuard — Adaptive Runtime Recovery",
    layout="wide",
)

DEMO_PRESETS: dict[str, dict[str, str]] = {
    "Demo A: Stuck in a Loop": {
        "family": "repeated_identical_calls",
        "claim": "Detects zero progress on identical calls and recovers via RETRY_MODIFIED.",
    },
    "Demo B: Legitimate Pagination": {
        "family": "legitimate_pagination",
        "claim": "Proves LoopGuard does NOT blindly stop repeated tool calls when progress is positive.",
    },
    "Demo C: Persistent API Failure": {
        "family": "persistent_api_failure",
        "claim": "Detects exhausted retries and switches to an approved alternative tool (SWITCH_TOOL).",
    },
    "Custom Scenario": {
        "family": "",
        "claim": "Test any of the eight deterministic scenario families side-by-side.",
    },
}


@st.cache_resource
def _get_learned_policy() -> LearnedModelPolicy:
    return LearnedModelPolicy()


@st.cache_data
def _load_json(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _run_pair(family: str, seed: int, policy_name: str) -> dict[str, Any]:
    scenario = generate_scenario(family, seed=seed)
    unprot_runner = LoopGuardLangGraphRunner(policy=None)
    unprot_res = unprot_runner.run_scenario(scenario)

    policy = RuleBasedPolicy() if policy_name == "Rule-Based LoopGuard" else _get_learned_policy()
    prot_runner = LoopGuardLangGraphRunner(policy=policy)
    prot_res = prot_runner.run_scenario(scenario)

    extractor = FeatureExtractor()
    prot_feats = extractor.extract(
        prot_res.trajectory,
        intervention_count=len(prot_res.trajectory.interventions),
    )
    return {
        "scenario": scenario,
        "unprotected": unprot_res,
        "protected": prot_res,
        "features": prot_feats,
    }


st.title("LoopGuard: Adaptive Runtime Recovery for AI Agents")
st.caption(
    "Side-by-side proof that task-aware recovery rescues stuck agents without interrupting legitimate work."
)

# Top controls
with st.container(border=True):
    c_left, c_mid, c_right = st.columns([2, 1, 1], vertical_alignment="bottom")
    with c_left:
        preset = st.segmented_control(
            "Choose what to prove",
            options=list(DEMO_PRESETS.keys()),
            default="Demo A: Stuck in a Loop",
        )
        if preset is None:
            preset = "Demo A: Stuck in a Loop"
    with c_mid:
        policy_choice = st.segmented_control(
            "LoopGuard policy",
            options=["Adaptive Learned", "Rule-Based LoopGuard"],
            default="Adaptive Learned",
        )
        if policy_choice is None:
            policy_choice = "Adaptive Learned"
    with c_right:
        seed = st.number_input("Scenario seed", min_value=0, max_value=999, value=100, step=1)

    if preset == "Custom Scenario":
        family = st.selectbox("Scenario family", list(SCENARIO_FAMILIES))
    else:
        family = DEMO_PRESETS[preset]["family"]

    st.caption(f"**What this test demonstrates:** {DEMO_PRESETS[preset]['claim']}")

bundle = _run_pair(family, int(seed), policy_choice)
unprot = bundle["unprotected"]
prot = bundle["protected"]
feats = bundle["features"]
scenario = bundle["scenario"]

# 1. Clear Outcome Justification Banner
calls_saved = max(0, unprot.wasted_calls - prot.wasted_calls)
if scenario.is_legitimate_repetition:
    if prot.false_interventions == 0 and prot.trajectory.completed:
        st.success(
            f"LoopGuard allowed all {len(prot.trajectory.events)} calls to complete with **0 false interventions**. "
            f"Even though `{scenario.initial_tool}` ran repeatedly, each step returned new progress (`progress_trend = {feats.progress_trend:.2f}`), "
            "so LoopGuard chose `CONTINUE` instead of falsely halting.",
            title="Justified: Legitimate repetition was NOT interrupted",
            icon=":material/verified:",
        )
    else:
        st.warning(
            f"False interventions recorded: {prot.false_interventions}.",
            title="Unexpected interruption on legitimate work",
        )
else:
    actions_taken = [iv["action"] for iv in prot.trajectory.interventions]
    action_summary = ", ".join(dict.fromkeys(actions_taken)) if actions_taken else "bounded retry (`CONTINUE`)"
    if prot.trajectory.completed and not unprot.trajectory.completed:
        st.success(
            f"Without LoopGuard, the agent failed after {len(unprot.trajectory.events)} calls ({unprot.wasted_calls} wasted). "
            f"With **{policy_choice}**, LoopGuard intervened via **{action_summary}**, completed the task in "
            f"{len(prot.trajectory.events)} calls, and eliminated **{calls_saved} wasted tool calls**.",
            title="Justified: Unproductive execution recovered & task completed",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            f"Unprotected completed={unprot.trajectory.completed} ({unprot.wasted_calls} wasted) | "
            f"LoopGuard completed={prot.trajectory.completed} ({prot.wasted_calls} wasted, actions: {action_summary}).",
            title="Execution comparison",
            icon=":material/info:",
        )

# 2. Side-by-Side Before vs. After Comparison
st.subheader("1. Before vs. after execution (same task, same tools, same budget)")
col_before, col_after = st.columns(2)

with col_before:
    with st.container(border=True):
        st.markdown("#### Without LoopGuard (Unprotected Agent)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Completed", "Yes" if unprot.trajectory.completed else "No")
        m2.metric("Total calls", f"{len(unprot.trajectory.events)} / {scenario.max_budget}")
        m3.metric("Wasted calls", unprot.wasted_calls)

        unprot_rows = [
            {
                "Step": ev.step,
                "Tool": ev.tool_name,
                "Arguments": json.dumps(ev.arguments),
                "Progress": ev.progress_delta,
                "Error": ev.error or "-",
            }
            for ev in unprot.trajectory.events
        ]
        st.dataframe(pd.DataFrame(unprot_rows), width="stretch", hide_index=True)

with col_after:
    with st.container(border=True):
        st.markdown(f"#### With LoopGuard ({policy_choice})")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Completed",
            "Yes" if prot.trajectory.completed else "No",
            delta="Recovered" if (prot.trajectory.completed and not unprot.trajectory.completed) else None,
        )
        m2.metric("Total calls", f"{len(prot.trajectory.events)} / {scenario.max_budget}")
        m3.metric(
            "Wasted calls",
            prot.wasted_calls,
            delta=f"-{calls_saved} saved" if calls_saved > 0 else "0 false stops",
            delta_color="normal" if calls_saved > 0 else "off",
        )

        prot_rows = [
            {
                "Step": ev.step,
                "Tool": ev.tool_name,
                "Arguments": json.dumps(ev.arguments),
                "Progress": ev.progress_delta,
                "Error": ev.error or "-",
            }
            for ev in prot.trajectory.events
        ]
        st.dataframe(pd.DataFrame(prot_rows), width="stretch", hide_index=True)

# 3. Why LoopGuard Made That Decision
st.subheader("2. Why LoopGuard made this decision (signals, not hardcoded rules)")
sig_cols = st.columns(5)
sig_cols[0].metric("Repeated identical calls", feats.repeated_action_count)
sig_cols[1].metric("Same tool, new args", feats.same_tool_different_args_count)
sig_cols[2].metric("Steps since progress", feats.steps_since_progress)
sig_cols[3].metric("Consecutive errors", feats.consecutive_errors)
sig_cols[4].metric("Progress trend", f"{feats.progress_trend:.2f}")

if prot.trajectory.interventions:
    st.markdown("**Controller-validated recovery decisions:**")
    iv_df = pd.DataFrame(prot.trajectory.interventions)[
        ["step", "action", "confidence", "reason", "policy_name"]
    ]
    st.dataframe(iv_df, width="stretch", hide_index=True)
else:
    st.info(
        "No intervention was triggered because progress remained positive or within bounded retry limits.",
        icon=":material/shield:",
    )

# 4. Aggregate 400-Case Evidence
st.subheader("3. Aggregate evidence across 400 unseen scenarios")
bench_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_400_benchmark.json"))
ablation_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_ablations.json"))

if bench_data:
    configs = bench_data["configurations"]
    comp_rows = [
        {
            "Configuration": name,
            "Task Completion Rate (%)": m["task_completion_rate"],
            "Total Calls": m["total_tool_calls"],
            "Wasted Calls": m["wasted_tool_calls"],
            "Wasted Call Reduction (%)": m["wasted_call_reduction"] if m["wasted_call_reduction"] is not None else 0.0,
            "False Intervention Rate (%)": m["false_intervention_rate"],
        }
        for name, m in configs.items()
    ]
    comp_df = pd.DataFrame(comp_rows)
    b1, b2 = st.columns([3, 2])
    with b1:
        st.dataframe(comp_df, width="stretch", hide_index=True)
    with b2:
        st.bar_chart(
            comp_df.set_index("Configuration")[["Task Completion Rate (%)", "Wasted Call Reduction (%)"]],
            width="stretch",
        )
else:
    st.warning("Run `python -m loopguard.evaluation.ablation` to generate the 400-case benchmark report.")

if ablation_data:
    with st.expander("Ablation studies: why progress features & hard negatives matter"):
        st.json(ablation_data["studies"])
