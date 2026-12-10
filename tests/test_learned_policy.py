"""Tests for LearnedModelPolicy, dataset splits, and LangGraph integration."""

import json
from pathlib import Path

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.policy.model_policy import LearnedModelPolicy
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario


def test_dataset_splits_have_zero_group_leakage() -> None:
    data_dir = Path("data")
    groups: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        path = data_dir / f"{split}.jsonl"
        assert path.exists(), f"Missing {path}"
        groups[split] = {
            json.loads(line)["split_group"]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])


def test_learned_model_policy_runs_all_eight_held_out_scenarios_in_langgraph() -> None:
    policy = LearnedModelPolicy()
    runner = LoopGuardLangGraphRunner(policy=policy)
    scenarios = [generate_scenario(fam, seed=90) for fam in SCENARIO_FAMILIES]

    results = [runner.run_scenario(s) for s in scenarios]
    assert len(results) == 12
    assert all(r.trajectory.completed for r in results)
    assert sum(r.false_interventions for r in results) == 0
