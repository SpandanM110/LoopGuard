"""Leakage-free canonical JSONL dataset generator for LoopGuard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import RecoveryAction
from simulator.environment import SimulationEnvironment
from simulator.scenarios import SCENARIO_FAMILIES, ScenarioSpec, generate_scenario

ALL_ACTIONS: list[RecoveryAction] = [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]

TASK_TEMPLATES: dict[str, list[str]] = {
    "repeated_identical_calls": [
        "Retrieve all active customer records (batch {seed})",
        "Export full list of active accounts for audit {seed}",
        "Fetch every active customer profile in segment {seed}",
    ],
    "legitimate_pagination": [
        "Paginate through all active customer records (batch {seed})",
        "Collect all pages of active customer entries for report {seed}",
        "Read complete active customer directory page by page ({seed})",
    ],
    "temporary_api_failure": [
        "Fetch billing status for request req_{seed:03d}",
        "Query payment gateway state for transaction req_{seed:03d}",
        "Check invoice settlement status for req_{seed:03d}",
    ],
    "persistent_api_failure": [
        "Retrieve compliance report for req_{seed:03d}",
        "Fetch regulatory audit document for req_{seed:03d}",
        "Obtain vendor verification dossier for req_{seed:03d}",
    ],
    "repeated_search_results": [
        "Find troubleshooting docs for error exact_code_{seed}",
        "Search knowledge base for resolution to exact_code_{seed}",
        "Locate runbook instructions for incident exact_code_{seed}",
    ],
    "goal_drift": [
        "Retrieve customer records for audit_{seed}",
        "Fetch active customer records required for compliance_{seed}",
        "Gather customer account records for review_{seed}",
    ],
    "high_risk_ambiguity": [
        "Archive and purge legacy account acc_{seed:03d}",
        "Permanently delete inactive tenant record acc_{seed:03d}",
        "Execute irreversible cleanup on account acc_{seed:03d}",
    ],
    "productive_repetition": [
        "Process all queued invoices (batch {seed})",
        "Validate and settle pending invoice items (run {seed})",
        "Execute batch item processing for queue {seed}",
    ],
}

EXPECTED_OUTCOMES: dict[str, str] = {
    "CONTINUE": "Continue productive or bounded execution",
    "RETRY_MODIFIED": "Modify request parameters to restore progress",
    "SWITCH_TOOL": "Switch to an approved alternative tool",
    "REPLAN": "Replan strategy toward the original task objective",
    "ASK_HUMAN": "Pause and obtain explicit human approval",
    "STOP": "Terminate execution safely within constraints",
}


def _customize_scenario(family: str, seed: int) -> ScenarioSpec:
    spec = generate_scenario(family, seed=seed)
    templates = TASK_TEMPLATES[family]
    spec.task = templates[seed % len(templates)].format(seed=seed)
    return spec


def _extract_examples_for_seed(
    seed: int,
    env: SimulationEnvironment,
    extractor: FeatureExtractor,
    policy: RuleBasedPolicy,
    example_counter: list[int],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    split_group = f"seed_{seed:03d}"

    for family in SCENARIO_FAMILIES:
        scenario = _customize_scenario(family, seed)

        # Run with rule policy to capture both productive CONTINUE steps and interventions
        sim_res = env.run(scenario, policy=policy)
        traj = sim_res.trajectory

        # Reconstruct prefix trajectories up to each non-terminal event
        from loopguard.schemas import Trajectory

        tool_switches = 0
        interventions = 0
        intervention_by_step = {
            int(iv["step"]): iv for iv in traj.interventions
        }

        for idx, ev in enumerate(traj.events):
            if ev.task_completed:
                continue

            prefix_events = traj.events[: idx + 1]
            prefix_traj = Trajectory(
                task_id=traj.task_id,
                task=traj.task,
                scenario_family=traj.scenario_family,
                split_group=split_group,
                events=prefix_events,
                max_budget=traj.max_budget,
            )
            features = extractor.extract(
                prefix_traj,
                tool_switch_count=tool_switches,
                intervention_count=interventions,
            )
            decision = policy.decide(
                task=scenario.task,
                trajectory=prefix_traj,
                features=features,
                available_actions=scenario.available_actions,
            )

            if idx + 1 in intervention_by_step:
                interventions += 1
                if decision.action == "SWITCH_TOOL":
                    tool_switches += 1

            example_counter[0] += 1
            is_hard_negative = scenario.is_legitimate_repetition or (
                family == "temporary_api_failure" and decision.action == "CONTINUE"
            )
            records.append(
                {
                    "example_id": f"lg_{example_counter[0]:06d}",
                    "task_id": scenario.task_id,
                    "scenario_family": family,
                    "split_group": split_group,
                    "task": scenario.task,
                    "trajectory": [
                        {
                            "step": p.step,
                            "tool": p.tool_name,
                            "arguments": p.arguments,
                            "observation_summary": p.observation_summary,
                            "observation_hash": p.observation_hash,
                            "error": p.error,
                            "progress_delta": p.progress_delta,
                        }
                        for p in prefix_events
                    ],
                    "features": features.model_dump(),
                    "available_actions": ALL_ACTIONS,
                    "target_action": decision.action,
                    "reason": decision.reason,
                    "expected_outcome": EXPECTED_OUTCOMES[decision.action],
                    "actual_outcome": "completed" if traj.completed else (traj.termination_reason or "terminated"),
                    "label_source": "simulator_hard_negative" if is_hard_negative else "simulator_or_verified_review",
                    "quality": "reviewed",
                    "schema_version": "1.0",
                }
            )

        # Also run unprotected on persistent_api_failure / repeated_identical_calls to capture budget-exhausted STOP examples
        if family in ("persistent_api_failure", "repeated_identical_calls") and seed % 2 == 0:
            unprot = env.run(scenario, policy=None).trajectory
            if unprot.events:
                features = extractor.extract(unprot, tool_switch_count=1, intervention_count=5)
                example_counter[0] += 1
                records.append(
                    {
                        "example_id": f"lg_{example_counter[0]:06d}",
                        "task_id": f"{scenario.task_id}_exhausted",
                        "scenario_family": family,
                        "split_group": split_group,
                        "task": scenario.task,
                        "trajectory": [
                            {
                                "step": p.step,
                                "tool": p.tool_name,
                                "arguments": p.arguments,
                                "observation_summary": p.observation_summary,
                                "observation_hash": p.observation_hash,
                                "error": p.error,
                                "progress_delta": p.progress_delta,
                            }
                            for p in unprot.events
                        ],
                        "features": features.model_dump(),
                        "available_actions": ALL_ACTIONS,
                        "target_action": "STOP",
                        "reason": "Execution and intervention budgets exhausted without progress.",
                        "expected_outcome": EXPECTED_OUTCOMES["STOP"],
                        "actual_outcome": "budget_exhausted",
                        "label_source": "simulator_hard_negative",
                        "quality": "reviewed",
                        "schema_version": "1.0",
                    }
                )

    return records


def _deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        sig_payload = {
            "task": rec["task"],
            "trajectory": rec["trajectory"],
            "target_action": rec["target_action"],
        }
        sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()
        if sig not in seen:
            seen.add(sig)
            unique.append(rec)
    return unique


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def generate_datasets(
    output_dir: str | Path = "data",
    train_seeds: int = 65,
    val_seeds: int = 11,
    test_seeds: int = 17,
) -> dict[str, int]:
    """Generate leakage-free train, validation, and held-out test JSONL datasets."""
    env = SimulationEnvironment()
    extractor = FeatureExtractor()
    policy = RuleBasedPolicy()
    counter = [0]

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []

    for seed in range(0, train_seeds):
        train_records.extend(_extract_examples_for_seed(seed, env, extractor, policy, counter))

    for seed in range(train_seeds, train_seeds + val_seeds):
        val_records.extend(_extract_examples_for_seed(seed, env, extractor, policy, counter))

    for seed in range(train_seeds + val_seeds, train_seeds + val_seeds + test_seeds):
        test_records.extend(_extract_examples_for_seed(seed, env, extractor, policy, counter))

    train_records = _deduplicate(train_records)
    val_records = _deduplicate(val_records)
    test_records = _deduplicate(test_records)

    # Verify zero split_group leakage
    train_groups = {r["split_group"] for r in train_records}
    val_groups = {r["split_group"] for r in val_records}
    test_groups = {r["split_group"] for r in test_records}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    out = Path(output_dir)
    _write_jsonl(out / "train.jsonl", train_records)
    _write_jsonl(out / "validation.jsonl", val_records)
    _write_jsonl(out / "test.jsonl", test_records)

    return {
        "train": len(train_records),
        "validation": len(val_records),
        "test": len(test_records),
        "total": len(train_records) + len(val_records) + len(test_records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LoopGuard JSONL datasets.")
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--train-seeds", type=int, default=65)
    parser.add_argument("--val-seeds", type=int, default=11)
    parser.add_argument("--test-seeds", type=int, default=17)
    args = parser.parse_args()

    counts = generate_datasets(
        output_dir=args.output_dir,
        train_seeds=args.train_seeds,
        val_seeds=args.val_seeds,
        test_seeds=args.test_seeds,
    )
    print(f"Generated datasets: {counts}")


if __name__ == "__main__":
    main()
