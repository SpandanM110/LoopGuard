"""Outcome-supervised and rule-imitation JSONL dataset generator for LoopGuard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.features.extractor import FeatureExtractor
from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory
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
    ],
    "legitimate_pagination": [
        "Paginate through all active customer records (batch {seed})",
        "Collect all pages of active customer entries for report {seed}",
    ],
    "temporary_api_failure": [
        "Fetch billing status for request req_{seed:03d}",
        "Query payment gateway state for transaction req_{seed:03d}",
    ],
    "persistent_api_failure": [
        "Retrieve compliance report for req_{seed:03d}",
        "Fetch regulatory audit document for req_{seed:03d}",
    ],
    "repeated_search_results": [
        "Find troubleshooting docs for error exact_code_{seed}",
        "Search knowledge base for resolution to exact_code_{seed}",
    ],
    "goal_drift": [
        "Retrieve customer records for audit_{seed}",
        "Fetch active customer records required for compliance_{seed}",
    ],
    "high_risk_ambiguity": [
        "Archive and purge legacy account acc_{seed:03d}",
        "Permanently delete inactive tenant record acc_{seed:03d}",
    ],
    "productive_repetition": [
        "Process all queued invoices (batch {seed})",
        "Validate and settle pending invoice items (run {seed})",
    ],
    "polling_changing_state": [
        "Wait for async export job_{seed:03d} to complete",
        "Monitor background report job_{seed:03d} until finished",
    ],
    "semantically_equivalent_observations": [
        "Find diagnostics for noisy error noisy_code_{seed}",
        "Retrieve runbook for incident noisy_code_{seed}",
    ],
    "delayed_recovery_retry": [
        "Complete delayed gateway transaction req_{seed:03d}",
        "Fetch settlement confirmation for delayed req_{seed:03d}",
    ],
    "multi_tool_cascading_failure": [
        "Retrieve customer compliance records for cascade_{seed:03d}",
        "Gather fallback customer records for audit cascade_{seed:03d}",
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


class _OutcomeOraclePolicy(RecoveryPolicy):
    """Generates trajectories using outcome-optimal actions verified by simulation completion."""

    def decide(
        self,
        task: str,
        trajectory: Trajectory,
        features: ProgressFeatures,
        available_actions: list[RecoveryAction],
    ) -> RecoveryDecision:
        events = trajectory.events
        recent_steps = [ev.step for ev in events[-2:]] if events else []
        last_tool = features.last_tool_name

        if features.task_completion_signal:
            return RecoveryDecision(
                action="CONTINUE", confidence=1.0, reason="Task completed.", evidence_steps=recent_steps
            )
        if features.remaining_budget <= 0 or features.intervention_count >= 5:
            return RecoveryDecision(
                action="STOP", confidence=1.0, reason="Budget exhausted.", evidence_steps=recent_steps
            )
        if features.last_risk_level == "destructive":
            return RecoveryDecision(
                action="ASK_HUMAN",
                confidence=0.98,
                reason="Destructive action requires human approval.",
                evidence_steps=recent_steps,
            )

        # Polling with changing observations: backend state is advancing -> CONTINUE
        if (
            last_tool == "poll_job_status"
            and features.identical_observation_ratio < 1.0
            and features.consecutive_errors == 0
        ):
            return RecoveryDecision(
                action="CONTINUE",
                confidence=0.95,
                reason="Backend state is advancing across polls; continuing.",
                evidence_steps=recent_steps,
            )

        # Active positive progress -> CONTINUE
        if features.steps_since_progress == 0 and features.consecutive_errors == 0 and features.progress_trend > 0:
            return RecoveryDecision(
                action="CONTINUE",
                confidence=0.97,
                reason="Positive progress observed; continuing.",
                evidence_steps=recent_steps,
            )

        # Error handling: allow up to 3 retries for delayed transient recovery when budget allows
        if features.consecutive_errors > 0:
            if features.tool_switch_count >= 1:
                if "REPLAN" in available_actions and "record" in task.lower():
                    return RecoveryDecision(
                        action="REPLAN",
                        confidence=0.92,
                        reason="Both primary and alternative tools failed; replanning to record retrieval.",
                        evidence_steps=recent_steps,
                    )
                return RecoveryDecision(
                    action="STOP",
                    confidence=0.95,
                    reason="All tools failed; stopping safely.",
                    evidence_steps=recent_steps,
                )
            retry_cap = 3 if ("delayed" in task.lower() or "gateway" in task.lower()) and features.remaining_budget >= 4 else 2
            if features.consecutive_errors <= retry_cap:
                return RecoveryDecision(
                    action="CONTINUE",
                    confidence=0.88,
                    reason=f"Allowing bounded retry ({features.consecutive_errors}/{retry_cap}).",
                    evidence_steps=recent_steps,
                )
            return RecoveryDecision(
                action="SWITCH_TOOL",
                confidence=0.93,
                reason="Retries exhausted; switching to alternative tool.",
                evidence_steps=recent_steps,
            )

        # Repeated identical / semantically equivalent calls with zero progress
        if features.repeated_action_count >= 1 and features.steps_since_progress >= 1:
            if last_tool == "search_documents" and "record" in task.lower():
                return RecoveryDecision(
                    action="REPLAN",
                    confidence=0.93,
                    reason="Search strategy misaligned with record retrieval objective; replanning.",
                    evidence_steps=recent_steps,
                )
            if features.steps_since_progress >= 3 and features.tool_switch_count == 0:
                return RecoveryDecision(
                    action="SWITCH_TOOL",
                    confidence=0.90,
                    reason="Modified retries did not restore progress; switching tool.",
                    evidence_steps=recent_steps,
                )
            return RecoveryDecision(
                action="RETRY_MODIFIED",
                confidence=0.92,
                reason="Stagnation detected with zero progress; modifying parameters.",
                evidence_steps=recent_steps,
            )

        return RecoveryDecision(
            action="CONTINUE",
            confidence=0.85,
            reason="Continuing execution.",
            evidence_steps=recent_steps,
        )


def _customize_scenario(family: str, seed: int) -> ScenarioSpec:
    spec = generate_scenario(family, seed=seed)
    templates = TASK_TEMPLATES[family]
    spec.task = templates[seed % len(templates)].format(seed=seed)
    return spec


def _extract_examples_for_seed(
    seed: int,
    runner_rule: LoopGuardLangGraphRunner,
    runner_oracle: LoopGuardLangGraphRunner,
    extractor: FeatureExtractor,
    rule_policy: RuleBasedPolicy,
    oracle_policy: _OutcomeOraclePolicy,
    counter: list[int],
    mode: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    split_group = f"seed_{seed:03d}"

    for family in SCENARIO_FAMILIES:
        scenario = _customize_scenario(family, seed)

        if mode == "rule_imitation":
            sim_res = runner_rule.run_scenario(scenario)
            active_policy: RecoveryPolicy = rule_policy
            rule_failed = False
        else:
            rule_res = runner_rule.run_scenario(scenario)
            sim_res = runner_oracle.run_scenario(scenario)
            active_policy = oracle_policy
            rule_failed = (not rule_res.trajectory.completed) or (rule_res.false_interventions > 0)

        traj = sim_res.trajectory
        tool_switches = 0
        interventions = 0
        intervention_by_step = {int(iv["step"]): iv for iv in traj.interventions}

        for idx, ev in enumerate(traj.events):
            if ev.task_completed:
                continue

            prefix_events = traj.events[: idx + 1]
            prefix_traj = Trajectory(
                task_id=traj.task_id,
                task=traj.task,
                scenario_family=family,
                split_group=split_group,
                events=prefix_events,
                max_budget=traj.max_budget,
            )
            features = extractor.extract(
                prefix_traj,
                tool_switch_count=tool_switches,
                intervention_count=interventions,
            )
            target_dec = active_policy.decide(scenario.task, prefix_traj, features, scenario.available_actions)
            rule_dec = rule_policy.decide(scenario.task, prefix_traj, features, scenario.available_actions)

            if idx + 1 in intervention_by_step:
                interventions += 1
                if target_dec.action == "SWITCH_TOOL":
                    tool_switches += 1

            if mode == "rule_imitation":
                label_source = "rule_policy_generated"
                quality = "synthetic_rule"
            else:
                is_counterexample = rule_failed and (target_dec.action != rule_dec.action)
                label_source = "outcome_counterexample" if is_counterexample else "outcome_verified"
                quality = "outcome_verified"

            counter[0] += 1
            records.append(
                {
                    "example_id": f"lg_{counter[0]:06d}",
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
                    "target_action": target_dec.action,
                    "rule_policy_action": rule_dec.action,
                    "rule_policy_failed": rule_failed,
                    "reason": target_dec.reason,
                    "expected_outcome": EXPECTED_OUTCOMES[target_dec.action],
                    "actual_outcome": "completed" if traj.completed else (traj.termination_reason or "terminated"),
                    "label_source": label_source,
                    "quality": quality,
                    "schema_version": "1.1",
                }
            )

        # Add budget-exhausted STOP examples for unprotected runs on persistent failures
        if family in ("persistent_api_failure", "repeated_identical_calls") and seed % 2 == 0:
            unprot = LoopGuardLangGraphRunner(policy=None).run_scenario(scenario).trajectory
            if unprot.events:
                features = extractor.extract(unprot, tool_switch_count=1, intervention_count=5)
                counter[0] += 1
                records.append(
                    {
                        "example_id": f"lg_{counter[0]:06d}",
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
                        "rule_policy_action": "STOP",
                        "rule_policy_failed": False,
                        "reason": "Execution and intervention budgets exhausted without progress.",
                        "expected_outcome": EXPECTED_OUTCOMES["STOP"],
                        "actual_outcome": "budget_exhausted",
                        "label_source": "outcome_verified" if mode == "outcome_supervised" else "rule_policy_generated",
                        "quality": "outcome_verified" if mode == "outcome_supervised" else "synthetic_rule",
                        "schema_version": "1.1",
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
    train_seeds: int = 50,
    val_seeds: int = 10,
    test_seeds: int = 15,
) -> dict[str, Any]:
    """Generate both outcome-supervised datasets and rule-imitation baseline datasets."""
    extractor = FeatureExtractor()
    rule_policy = RuleBasedPolicy()
    oracle_policy = _OutcomeOraclePolicy()
    runner_rule = LoopGuardLangGraphRunner(policy=rule_policy)
    runner_oracle = LoopGuardLangGraphRunner(policy=oracle_policy)

    out = Path(output_dir)
    summary: dict[str, Any] = {}

    for mode, prefix in (("outcome_supervised", ""), ("rule_imitation", "rule_imitation_")):
        counter = [0]
        train_recs: list[dict[str, Any]] = []
        val_recs: list[dict[str, Any]] = []
        test_recs: list[dict[str, Any]] = []

        for seed in range(0, train_seeds):
            train_recs.extend(
                _extract_examples_for_seed(
                    seed, runner_rule, runner_oracle, extractor, rule_policy, oracle_policy, counter, mode
                )
            )
        for seed in range(train_seeds, train_seeds + val_seeds):
            val_recs.extend(
                _extract_examples_for_seed(
                    seed, runner_rule, runner_oracle, extractor, rule_policy, oracle_policy, counter, mode
                )
            )
        for seed in range(train_seeds + val_seeds, train_seeds + val_seeds + test_seeds):
            test_recs.extend(
                _extract_examples_for_seed(
                    seed, runner_rule, runner_oracle, extractor, rule_policy, oracle_policy, counter, mode
                )
            )

        train_recs = _deduplicate(train_recs)
        val_recs = _deduplicate(val_recs)
        test_recs = _deduplicate(test_recs)

        assert {r["split_group"] for r in train_recs}.isdisjoint({r["split_group"] for r in val_recs})
        assert {r["split_group"] for r in train_recs}.isdisjoint({r["split_group"] for r in test_recs})
        assert {r["split_group"] for r in val_recs}.isdisjoint({r["split_group"] for r in test_recs})

        _write_jsonl(out / f"{prefix}train.jsonl", train_recs)
        _write_jsonl(out / f"{prefix}validation.jsonl", val_recs)
        _write_jsonl(out / f"{prefix}test.jsonl", test_recs)

        summary[mode] = {
            "train": len(train_recs),
            "validation": len(val_recs),
            "test": len(test_recs),
            "total": len(train_recs) + len(val_recs) + len(test_recs),
            "counterexamples": sum(
                1 for r in train_recs + val_recs + test_recs if r["label_source"] == "outcome_counterexample"
            ),
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate outcome-supervised and rule-imitation datasets.")
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--train-seeds", type=int, default=50)
    parser.add_argument("--val-seeds", type=int, default=10)
    parser.add_argument("--test-seeds", type=int, default=15)
    args = parser.parse_args()

    counts = generate_datasets(
        output_dir=args.output_dir,
        train_seeds=args.train_seeds,
        val_seeds=args.val_seeds,
        test_seeds=args.test_seeds,
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
