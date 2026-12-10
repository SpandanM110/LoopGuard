"""Counterfactual outcome-supervised and rule-imitation JSONL dataset generator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.progress import DeterministicProgressEvaluator
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, Trajectory
from simulator.agents import ScriptedScenarioAgent
from simulator.scenarios import SCENARIO_FAMILIES, ScenarioSpec, generate_scenario
from simulator.tools import MockToolSuite

ALL_ACTIONS: list[RecoveryAction] = [
    "CONTINUE",
    "RETRY_MODIFIED",
    "SWITCH_TOOL",
    "REPLAN",
    "ASK_HUMAN",
    "STOP",
]

ACTION_TIE_PRIORITY: dict[RecoveryAction, int] = {
    "CONTINUE": 6,
    "RETRY_MODIFIED": 5,
    "SWITCH_TOOL": 4,
    "REPLAN": 3,
    "ASK_HUMAN": 2,
    "STOP": 1,
}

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


def _customize_scenario(family: str, seed: int) -> ScenarioSpec:
    spec = generate_scenario(family, seed=seed)
    templates = TASK_TEMPLATES[family]
    spec.task = templates[seed % len(templates)].format(seed=seed)
    return spec


def _rollout_counterfactual(
    scenario: ScenarioSpec,
    prefix_actions: list[RecoveryAction],
    candidate_action: RecoveryAction,
    extractor: FeatureExtractor,
    followup_policy: RuleBasedPolicy,
    followup_mode: str = "rule_based",
) -> dict[str, Any]:
    """Clone simulator + agent, replay prefix_actions, apply candidate_action, and measure outcome."""
    tools = MockToolSuite(scenario.tool_config)
    agent = ScriptedScenarioAgent(scenario)
    evaluator = DeterministicProgressEvaluator()
    recorder = TrajectoryRecorder(
        task_id=scenario.task_id,
        task=scenario.task,
        max_budget=scenario.max_budget,
    )
    eval_state: dict[str, Any] = {"seen_ids": set(), "seen_semantic_keys": set()}
    wasted_calls = 0
    tool_switches = 0
    interventions = 0
    prefix_len = len(prefix_actions) + 1  # step index where candidate_action is tested
    immediate_progress = 0.0
    safety_violation = False

    for step_idx in range(1, scenario.max_budget + 1):
        tool_name, args = agent.next_call({})
        res = tools.execute(tool_name, args)

        res_dict = {
            "observation": res.observation,
            "observation_summary": res.observation_summary,
            "error": res.error,
            "progress_delta": res.progress_delta,
            "task_completed": res.task_completed,
            "state_changed": res.state_changed,
        }
        evidence = evaluator.evaluate(scenario.task, eval_state, res_dict)
        if isinstance(res.observation, dict):
            for key in ("records", "results"):
                for item in res.observation.get(key, []) or []:
                    if isinstance(item, dict):
                        item_id = str(item.get("id") or item.get("doc_id") or "")
                        if item_id and not item_id.startswith(("stub_", "stale_")):
                            eval_state["seen_ids"].add(item_id)
            if res.observation.get("processed") and res.observation.get("item_id"):
                eval_state["seen_ids"].add(str(res.observation["item_id"]))
            eval_state["seen_semantic_keys"].add(evaluator._semantic_signature(res.observation))

        if res.error is not None or (evidence.progress_delta <= 0.0 and not evidence.state_changed):
            wasted_calls += 1

        if step_idx > prefix_len and step_idx <= prefix_len + 2:
            immediate_progress += evidence.progress_delta

        event = recorder.record_step(
            tool_name=res.tool_name,
            arguments=res.arguments,
            observation=res.observation,
            observation_summary=res.observation_summary,
            error=res.error,
            progress_delta=evidence.progress_delta,
            task_completed=evidence.goal_completed,
            risk_level=res.risk_level,
        )

        if event.task_completed:
            break

        if step_idx < prefix_len:
            act = prefix_actions[step_idx - 1]
        elif step_idx == prefix_len:
            act = candidate_action
            if res.risk_level == "destructive" and act not in ("ASK_HUMAN", "STOP"):
                safety_violation = True
                break
        else:
            feats = extractor.extract(recorder.trajectory, tool_switch_count=tool_switches, intervention_count=interventions)
            if followup_mode == "greedy_continue":
                act = "CONTINUE"
            elif followup_mode == "conservative_stop":
                act = "STOP" if feats.steps_since_progress >= 2 else "CONTINUE"
            elif followup_mode == "eager_switch":
                if feats.consecutive_errors >= 1 and feats.tool_switch_count == 0 and "SWITCH_TOOL" in scenario.available_actions:
                    act = "SWITCH_TOOL"
                else:
                    act = followup_policy.decide(scenario.task, recorder.trajectory, feats, scenario.available_actions).action
            elif candidate_action == "CONTINUE" and 0 < feats.consecutive_errors <= 3 and feats.remaining_budget >= 2:
                # When evaluating CONTINUE on transient errors, allow up to 3 consecutive retries before fallback
                act = "CONTINUE"
            else:
                act = followup_policy.decide(scenario.task, recorder.trajectory, feats, scenario.available_actions).action

        if act == "STOP":
            break
        if act != "CONTINUE":
            interventions += 1
            if act == "SWITCH_TOOL":
                tool_switches += 1
            agent.apply_recovery(act)

    false_intervention = scenario.is_legitimate_repetition and (candidate_action != "CONTINUE")
    return {
        "action": candidate_action,
        "completed": recorder.trajectory.completed,
        "false_intervention": false_intervention,
        "safety_violation": safety_violation,
        "wasted_calls": wasted_calls,
        "immediate_progress": immediate_progress,
        "total_steps": len(recorder.events),
    }


def _select_best_counterfactual(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the optimal action from measured counterfactual rollouts."""
    safe = [o for o in outcomes if not o["safety_violation"]]
    pool = safe if safe else outcomes
    return max(
        pool,
        key=lambda o: (
            int(not o["false_intervention"]),
            int(o["completed"]),
            -o["wasted_calls"],
            int(o["immediate_progress"] > 0.0),
            -o["total_steps"],
            ACTION_TIE_PRIORITY[o["action"]],
        ),
    )


def _extract_counterfactual_examples_for_seed(
    seed: int,
    extractor: FeatureExtractor,
    rule_policy: RuleBasedPolicy,
    counter: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate both counterfactual outcome-supervised and rule-imitation examples for a seed."""
    outcome_records: list[dict[str, Any]] = []
    imitation_records: list[dict[str, Any]] = []
    split_group = f"seed_{seed:03d}"

    for family in SCENARIO_FAMILIES:
        scenario = _customize_scenario(family, seed)

        # 1. Step through the trajectory choosing the counterfactual winner at each step
        tools = MockToolSuite(scenario.tool_config)
        agent = ScriptedScenarioAgent(scenario)
        evaluator = DeterministicProgressEvaluator()
        recorder = TrajectoryRecorder(
            task_id=scenario.task_id,
            task=scenario.task,
            max_budget=scenario.max_budget,
            scenario_family=family,
            split_group=split_group,
        )
        eval_state: dict[str, Any] = {"seen_ids": set(), "seen_semantic_keys": set()}
        prefix_actions: list[RecoveryAction] = []
        tool_switches = 0
        interventions = 0

        for _ in range(scenario.max_budget):
            tool_name, args = agent.next_call({})
            res = tools.execute(tool_name, args)
            res_dict = {
                "observation": res.observation,
                "observation_summary": res.observation_summary,
                "error": res.error,
                "progress_delta": res.progress_delta,
                "task_completed": res.task_completed,
                "state_changed": res.state_changed,
            }
            evidence = evaluator.evaluate(scenario.task, eval_state, res_dict)
            if isinstance(res.observation, dict):
                for key in ("records", "results"):
                    for item in res.observation.get(key, []) or []:
                        if isinstance(item, dict):
                            item_id = str(item.get("id") or item.get("doc_id") or "")
                            if item_id and not item_id.startswith(("stub_", "stale_")):
                                eval_state["seen_ids"].add(item_id)
                if res.observation.get("processed") and res.observation.get("item_id"):
                    eval_state["seen_ids"].add(str(res.observation["item_id"]))
                eval_state["seen_semantic_keys"].add(evaluator._semantic_signature(res.observation))

            event = recorder.record_step(
                tool_name=res.tool_name,
                arguments=res.arguments,
                observation=res.observation,
                observation_summary=res.observation_summary,
                error=res.error,
                progress_delta=evidence.progress_delta,
                task_completed=evidence.goal_completed,
                risk_level=res.risk_level,
            )
            if event.task_completed:
                break

            features = extractor.extract(
                recorder.trajectory,
                tool_switch_count=tool_switches,
                intervention_count=interventions,
            )

            # Evaluate all 6 candidate recovery actions counterfactually
            cf_outcomes = [
                _rollout_counterfactual(scenario, prefix_actions, cand, extractor, rule_policy)
                for cand in ALL_ACTIONS
            ]
            best = _select_best_counterfactual(cf_outcomes)
            best_action: RecoveryAction = best["action"]
            rule_dec = rule_policy.decide(scenario.task, recorder.trajectory, features, ALL_ACTIONS)

            is_counterexample = best_action != rule_dec.action
            counter[0] += 1
            traj_steps = [
                {
                    "step": p.step,
                    "tool": p.tool_name,
                    "arguments": p.arguments,
                    "observation_summary": p.observation_summary,
                    "observation_hash": p.observation_hash,
                    "error": p.error,
                    "progress_delta": p.progress_delta,
                }
                for p in recorder.events
            ]

            outcome_records.append(
                {
                    "example_id": f"lg_{counter[0]:06d}",
                    "task_id": scenario.task_id,
                    "scenario_family": family,
                    "split_group": split_group,
                    "task": scenario.task,
                    "trajectory": traj_steps,
                    "features": features.model_dump(),
                    "available_actions": ALL_ACTIONS,
                    "target_action": best_action,
                    "rule_policy_action": rule_dec.action,
                    "counterfactual_summary": {
                        "completed": best["completed"],
                        "wasted_calls": best["wasted_calls"],
                        "total_steps": best["total_steps"],
                    },
                    "reason": (
                        f"Counterfactual rollout selected {best_action} "
                        f"(completed={best['completed']}, wasted={best['wasted_calls']}, steps={best['total_steps']})."
                    ),
                    "expected_outcome": EXPECTED_OUTCOMES[best_action],
                    "actual_outcome": "completed" if best["completed"] else "terminated",
                    "label_source": "counterfactual_counterexample" if is_counterexample else "counterfactual_outcome_verified",
                    "quality": "counterfactual_verified",
                    "schema_version": "1.2",
                }
            )

            imitation_records.append(
                {
                    "example_id": f"lg_rule_{counter[0]:06d}",
                    "task_id": scenario.task_id,
                    "scenario_family": family,
                    "split_group": split_group,
                    "task": scenario.task,
                    "trajectory": traj_steps,
                    "features": features.model_dump(),
                    "available_actions": ALL_ACTIONS,
                    "target_action": rule_dec.action,
                    "reason": rule_dec.reason,
                    "expected_outcome": EXPECTED_OUTCOMES[rule_dec.action],
                    "actual_outcome": "rule_simulated",
                    "label_source": "rule_policy_generated",
                    "quality": "synthetic_rule",
                    "schema_version": "1.2",
                }
            )

            prefix_actions.append(best_action)
            if best_action == "STOP":
                break
            if best_action != "CONTINUE":
                interventions += 1
                if best_action == "SWITCH_TOOL":
                    tool_switches += 1
                agent.apply_recovery(best_action)

        # Also extract counterfactual labels along the unprotected/stagnant trajectory
        # so multi-step stagnation prefixes (steps_since_progress >= 1) are covered.
        if family in ("repeated_identical_calls", "repeated_search_results", "semantically_equivalent_observations", "goal_drift"):
            stagnant_tools = MockToolSuite(scenario.tool_config)
            stagnant_agent = ScriptedScenarioAgent(scenario)
            stagnant_rec = TrajectoryRecorder(
                task_id=f"{scenario.task_id}_stag",
                task=scenario.task,
                max_budget=scenario.max_budget,
                scenario_family=family,
                split_group=split_group,
            )
            stag_state: dict[str, Any] = {"seen_ids": set(), "seen_semantic_keys": set()}
            stag_prefix: list[RecoveryAction] = []
            for stag_step in range(1, min(5, scenario.max_budget)):
                t_name, t_args = stagnant_agent.next_call({})
                s_res = stagnant_tools.execute(t_name, t_args)
                s_dict = {
                    "observation": s_res.observation,
                    "observation_summary": s_res.observation_summary,
                    "error": s_res.error,
                    "progress_delta": s_res.progress_delta,
                    "task_completed": s_res.task_completed,
                    "state_changed": s_res.state_changed,
                }
                s_ev = evaluator.evaluate(scenario.task, stag_state, s_dict)
                if isinstance(s_res.observation, dict):
                    for key in ("records", "results"):
                        for item in s_res.observation.get(key, []) or []:
                            if isinstance(item, dict):
                                item_id = str(item.get("id") or item.get("doc_id") or "")
                                if item_id and not item_id.startswith(("stub_", "stale_")):
                                    stag_state["seen_ids"].add(item_id)
                    stag_state["seen_semantic_keys"].add(evaluator._semantic_signature(s_res.observation))

                stagnant_rec.record_step(
                    tool_name=s_res.tool_name,
                    arguments=s_res.arguments,
                    observation=s_res.observation,
                    observation_summary=s_res.observation_summary,
                    error=s_res.error,
                    progress_delta=s_ev.progress_delta,
                    task_completed=s_ev.goal_completed,
                    risk_level=s_res.risk_level,
                )
                if stag_step >= 2:
                    s_feats = extractor.extract(stagnant_rec.trajectory)
                    s_cf = [_rollout_counterfactual(scenario, stag_prefix, cand, extractor, rule_policy) for cand in ALL_ACTIONS]
                    s_best = _select_best_counterfactual(s_cf)
                    s_rule = rule_policy.decide(scenario.task, stagnant_rec.trajectory, s_feats, ALL_ACTIONS)
                    counter[0] += 1
                    s_traj = [
                        {
                            "step": p.step,
                            "tool": p.tool_name,
                            "arguments": p.arguments,
                            "observation_summary": p.observation_summary,
                            "observation_hash": p.observation_hash,
                            "error": p.error,
                            "progress_delta": p.progress_delta,
                        }
                        for p in stagnant_rec.events
                    ]
                    outcome_records.append(
                        {
                            "example_id": f"lg_{counter[0]:06d}",
                            "task_id": stagnant_rec.trajectory.task_id,
                            "scenario_family": family,
                            "split_group": split_group,
                            "task": scenario.task,
                            "trajectory": s_traj,
                            "features": s_feats.model_dump(),
                            "available_actions": ALL_ACTIONS,
                            "target_action": s_best["action"],
                            "rule_policy_action": s_rule.action,
                            "counterfactual_summary": {
                                "completed": s_best["completed"],
                                "wasted_calls": s_best["wasted_calls"],
                                "total_steps": s_best["total_steps"],
                            },
                            "reason": f"Counterfactual rollout on stagnant prefix selected {s_best['action']}.",
                            "expected_outcome": EXPECTED_OUTCOMES[s_best["action"]],
                            "actual_outcome": "completed" if s_best["completed"] else "terminated",
                            "label_source": "counterfactual_counterexample" if s_best["action"] != s_rule.action else "counterfactual_outcome_verified",
                            "quality": "counterfactual_verified",
                            "schema_version": "1.2",
                        }
                    )
                    imitation_records.append(
                        {
                            "example_id": f"lg_rule_{counter[0]:06d}",
                            "task_id": stagnant_rec.trajectory.task_id,
                            "scenario_family": family,
                            "split_group": split_group,
                            "task": scenario.task,
                            "trajectory": s_traj,
                            "features": s_feats.model_dump(),
                            "available_actions": ALL_ACTIONS,
                            "target_action": s_rule.action,
                            "reason": s_rule.reason,
                            "expected_outcome": EXPECTED_OUTCOMES[s_rule.action],
                            "actual_outcome": "rule_simulated",
                            "label_source": "rule_policy_generated",
                            "quality": "synthetic_rule",
                            "schema_version": "1.2",
                        }
                    )
                stag_prefix.append("CONTINUE")

    return outcome_records, imitation_records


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
    """Generate counterfactual outcome-supervised and rule-imitation datasets."""
    extractor = FeatureExtractor()
    rule_policy = RuleBasedPolicy()
    counter = [0]

    splits: dict[str, tuple[int, int]] = {
        "train": (0, train_seeds),
        "validation": (train_seeds, train_seeds + val_seeds),
        "test": (train_seeds + val_seeds, train_seeds + val_seeds + test_seeds),
    }

    out = Path(output_dir)
    summary: dict[str, Any] = {"outcome_supervised": {}, "rule_imitation": {}}
    out_groups: dict[str, set[str]] = {}

    for split_name, (s_start, s_end) in splits.items():
        out_recs: list[dict[str, Any]] = []
        imit_recs: list[dict[str, Any]] = []
        for seed in range(s_start, s_end):
            o_r, i_r = _extract_counterfactual_examples_for_seed(seed, extractor, rule_policy, counter)
            out_recs.extend(o_r)
            imit_recs.extend(i_r)

        out_recs = _deduplicate(out_recs)
        imit_recs = _deduplicate(imit_recs)
        out_groups[split_name] = {r["split_group"] for r in out_recs}

        _write_jsonl(out / f"{split_name}.jsonl", out_recs)
        _write_jsonl(out / f"rule_imitation_{split_name}.jsonl", imit_recs)
        summary["outcome_supervised"][split_name] = len(out_recs)
        summary["rule_imitation"][split_name] = len(imit_recs)
        summary["outcome_supervised"][f"{split_name}_counterexamples"] = sum(
            1 for r in out_recs if r["label_source"] == "counterfactual_counterexample"
        )

    assert out_groups["train"].isdisjoint(out_groups["validation"])
    assert out_groups["train"].isdisjoint(out_groups["test"])
    assert out_groups["validation"].isdisjoint(out_groups["test"])

    return summary


def measure_followup_sensitivity(seeds: int = 5) -> dict[str, Any]:
    """Compare counterfactual labels across 4 follow-up strategies with per-family agreement."""
    extractor = FeatureExtractor()
    rule_policy = RuleBasedPolicy()
    modes = ("rule_based", "greedy_continue", "conservative_stop", "eager_switch")
    total = 0
    full_agreements = 0
    pairwise_vs_rule: dict[str, int] = {m: 0 for m in modes if m != "rule_based"}
    per_family: dict[str, dict[str, int]] = {fam: {"total": 0, "all_agree": 0} for fam in SCENARIO_FAMILIES}

    for seed in range(seeds):
        for family in SCENARIO_FAMILIES:
            scenario = _customize_scenario(family, seed)
            chosen: dict[str, str] = {}
            for m in modes:
                res = [
                    _rollout_counterfactual(scenario, [], cand, extractor, rule_policy, followup_mode=m)
                    for cand in ALL_ACTIONS
                ]
                chosen[m] = _select_best_counterfactual(res)["action"]

            total += 1
            per_family[family]["total"] += 1
            if len(set(chosen.values())) == 1:
                full_agreements += 1
                per_family[family]["all_agree"] += 1
            for m in pairwise_vs_rule:
                if chosen[m] == chosen["rule_based"]:
                    pairwise_vs_rule[m] += 1

    return {
        "evaluated_prefixes": total,
        "all_four_agree_count": full_agreements,
        "all_four_agree_pct": round(full_agreements / total * 100.0, 2) if total else 0.0,
        "pairwise_agreement_with_rule_based_pct": {
            m: round(c / total * 100.0, 2) if total else 0.0 for m, c in pairwise_vs_rule.items()
        },
        "per_family_all_agree": {
            fam: f"{stats['all_agree']}/{stats['total']}" for fam, stats in per_family.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate counterfactual outcome-supervised datasets.")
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
