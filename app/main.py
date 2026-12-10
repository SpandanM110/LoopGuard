"""FastAPI runtime service for LoopGuard scenario execution and benchmark inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario

app = FastAPI(
    title="LoopGuard Runtime API",
    version="1.0.0",
    description="Adaptive Runtime Recovery for AI Agents",
)

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "demo_a_repetitive_execution": {
        "title": "Demo A: Repetitive Execution",
        "scenario_family": "repeated_identical_calls",
        "seed": 100,
        "description": "Agent repeatedly queries page 1 with zero progress; LoopGuard intervenes with RETRY_MODIFIED.",
    },
    "demo_b_legitimate_repetition": {
        "title": "Demo B: Legitimate Repetition",
        "scenario_family": "legitimate_pagination",
        "seed": 100,
        "description": "Agent advances through pages 1, 2, 3...; LoopGuard detects positive progress and chooses CONTINUE.",
    },
    "demo_c_strategy_failure": {
        "title": "Demo C: Strategy Failure",
        "scenario_family": "persistent_api_failure",
        "seed": 100,
        "description": "Agent hits persistent API errors; LoopGuard triggers SWITCH_TOOL to alternative_search.",
    },
}


class RunRequest(BaseModel):
    """Request payload for running a deterministic scenario."""

    scenario_family: str
    seed: int = Field(default=100, ge=0)
    policy_mode: Literal["unprotected", "rule_based", "adaptive_learned"] = "adaptive_learned"


@app.get("/health")
def health() -> dict[str, str]:
    """Service health check."""
    return {"status": "ok", "service": "loopguard"}


@app.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    """List supported scenario families and the three demo presets."""
    return {
        "scenario_families": list(SCENARIO_FAMILIES),
        "demo_presets": DEMO_PRESETS,
    }


@app.post("/run")
def run_scenario(req: RunRequest) -> dict[str, Any]:
    """Execute a scenario through LangGraph under the selected policy mode."""
    if req.scenario_family not in SCENARIO_FAMILIES:
        raise HTTPException(status_code=400, detail=f"Unknown scenario_family: {req.scenario_family}")

    if req.policy_mode == "unprotected":
        policy = None
    elif req.policy_mode == "rule_based":
        policy = RuleBasedPolicy()
    else:
        policy = LearnedModelPolicy()

    scenario = generate_scenario(req.scenario_family, seed=req.seed)
    runner = LoopGuardLangGraphRunner(policy=policy)
    result = runner.run_scenario(scenario)

    extractor = FeatureExtractor()
    features = extractor.extract(result.trajectory)

    return {
        "task_id": result.trajectory.task_id,
        "task": result.trajectory.task,
        "scenario_family": req.scenario_family,
        "policy_mode": req.policy_mode,
        "completed": result.trajectory.completed,
        "termination_reason": result.trajectory.termination_reason,
        "total_calls": len(result.trajectory.events),
        "wasted_calls": result.wasted_calls,
        "false_interventions": result.false_interventions,
        "final_features": features.model_dump(),
        "events": [ev.model_dump(mode="json") for ev in result.trajectory.events],
        "interventions": result.trajectory.interventions,
        "outcomes": [out.model_dump() for out in result.outcomes],
    }


@app.get("/benchmark")
def get_benchmark() -> dict[str, Any]:
    """Return the saved P2 400-case benchmark and ablation results if available."""
    bench_path = Path("benchmarks/results/p2_400_benchmark.json")
    ablation_path = Path("benchmarks/results/p2_ablations.json")
    return {
        "benchmark": json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None,
        "ablations": json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else None,
    }
