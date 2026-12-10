"""Streamlit demonstration dashboard for LoopGuard (3-policy side-by-side comparison)."""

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


st.title("LoopGuard: Adaptive Runtime Recovery for AI Agents")
st.caption(
    "Same task, same tools, same budget — comparing Unprotected vs. Rule-Based vs. Outcome-Supervised Adaptive."
)

with st.container(border=True):
    c_left, c_right = st.columns([3, 1], vertical_alignment="bottom")
    with c_left:
        preset = st.segmented_control(
            "Choose scenario to compare",
            options=list(DEMO_PRESETS.keys()),
            default="Demo C: Cascading Failure (Rules Fail, Adaptive Wins)",
        )
        if preset is None:
            preset = "Demo C: Cascading Failure (Rules Fail, Adaptive Wins)"
    with c_right:
        seed = st.number_input("Scenario seed", min_value=0, max_value=999, value=100, step=1)

    if preset == "Custom Scenario":
        family = st.selectbox("Scenario family", list(SCENARIO_FAMILIES))
    else:
        family = DEMO_PRESETS[preset]["family"]

    st.caption(f"**What this test demonstrates:** {DEMO_PRESETS[preset]['claim']}")

bundle = _run_three_way(family, int(seed))
unprot = bundle["unprotected"]
rule = bundle["rule_based"]
adaptive = bundle["adaptive"]
feats = bundle["features"]
scenario = bundle["scenario"]

# Outcome justification banner
if adaptive.trajectory.completed and not rule.trajectory.completed:
    st.success(
        f"Both Unprotected and Rule-Based failed (`{rule.trajectory.termination_reason}`), "
        f"while **Outcome-Supervised Adaptive** recovered via "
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
        f"Outcome-Supervised Adaptive completed the task in {len(adaptive.trajectory.events)} calls "
        f"(saving {saved} wasted calls vs. Unprotected, 0 false interventions).",
        title="Execution Summary",
        icon=":material/check_circle:",
    )

# 1. Three-column live comparison
st.subheader("1. Three-policy comparison (same task, same budget)")
cols = st.columns(3)
panels = [
    ("Unprotected Agent", unprot),
    ("Rule-Based LoopGuard", rule),
    ("Outcome-Supervised Adaptive", adaptive),
]

for col, (label, res) in zip(cols, panels):
    with col:
        with st.container(border=True):
            st.markdown(f"#### {label}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Completed", "Yes" if res.trajectory.completed else "No")
            m2.metric("Calls", f"{len(res.trajectory.events)}/{scenario.max_budget}")
            m3.metric("Wasted", res.wasted_calls)

            rows = [
                {
                    "Step": ev.step,
                    "Tool": ev.tool_name,
                    "Progress": ev.progress_delta,
                    "Error": "Err" if ev.error else "-",
                }
                for ev in res.trajectory.events
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            if res.trajectory.interventions:
                iv_df = pd.DataFrame(res.trajectory.interventions)[["step", "action", "confidence"]]
                st.dataframe(iv_df, width="stretch", hide_index=True)

# 2. Progress signals
st.subheader("2. Extracted task-level progress signals (scenario-agnostic)")
sig_cols = st.columns(5)
sig_cols[0].metric("Repeated identical calls", feats.repeated_action_count)
sig_cols[1].metric("Same tool, new args", feats.same_tool_different_args_count)
sig_cols[2].metric("Steps since progress", feats.steps_since_progress)
sig_cols[3].metric("Consecutive errors", feats.consecutive_errors)
sig_cols[4].metric("Progress trend", f"{feats.progress_trend:.2f}")

# 3. Aggregate Benchmark Comparison
st.subheader("3. Aggregate benchmark across all 12 scenario families")
bench_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_400_benchmark.json"))
ablation_data = _load_json(str(ROOT_DIR / "benchmarks/results/p2_ablations.json"))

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
        st.dataframe(comp_df, width="stretch", hide_index=True)
    with b2:
        st.bar_chart(
            comp_df.set_index("Configuration")[["TCR (%)", "RSR (%)", "WCR (%)"]],
            width="stretch",
        )

if ablation_data:
    with st.expander("Ablation studies: rule-imitation vs. outcome-supervised"):
        st.json(ablation_data["studies"])
