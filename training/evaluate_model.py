"""Evaluate Rule-Based, Rule-Imitation, Outcome-Supervised, and Adaption LLM policies on held-out tasks."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.evaluation.metrics import compute_benchmark_metrics
from loopguard.policy.adaption_policy import AdaptionLLMPolicy
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, Trajectory
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from training.train import load_jsonl_as_dataframe


def evaluate_held_out(
    data_dir: str | Path = "data",
    model_path: str | Path = "models/loopguard_policy_v1.joblib",
    imitation_path: str | Path = "models/loopguard_rule_imitation_v1.joblib",
    results_out: str | Path = "benchmarks/results/p1_model_evaluation.json",
    include_adaption: bool = False,
) -> dict[str, Any]:
    """Compare Rule-Based, Rule-Imitation, Outcome-Supervised, and optionally Adaption LLM."""
    load_dotenv()
    test_path = Path(data_dir) / "test.jsonl"
    X_test, y_test = load_jsonl_as_dataframe(test_path)
    raw_records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rule_policy = RuleBasedPolicy()
    rule_preds = [
        rule_policy.decide(
            r["task"],
            Trajectory(task_id=r["task_id"], task=r["task"], max_budget=20),
            ProgressFeatures.model_validate(r["features"]),
            r["available_actions"],
        ).action
        for r in raw_records
    ]
    rule_acc = float(accuracy_score(y_test, rule_preds))

    imitation_policy = LearnedModelPolicy(model_path=imitation_path)
    imitation_preds = list(imitation_policy.pipeline.predict(X_test))
    imitation_acc = float(accuracy_score(y_test, imitation_preds))

    outcome_policy = LearnedModelPolicy(model_path=model_path)
    t0 = time.perf_counter()
    outcome_preds = list(outcome_policy.pipeline.predict(X_test))
    infer_ms = (time.perf_counter() - t0) / max(1, len(X_test)) * 1000.0
    outcome_acc = float(accuracy_score(y_test, outcome_preds))

    # End-to-end LangGraph runtime evaluation on held-out seeds (60..69)
    held_out_scenarios = [
        generate_scenario(fam, seed=seed)
        for fam in SCENARIO_FAMILIES
        for seed in range(60, 70)
    ]

    unprot_res = [LoopGuardLangGraphRunner(policy=None).run_scenario(s) for s in held_out_scenarios]
    rule_res = [LoopGuardLangGraphRunner(policy=rule_policy).run_scenario(s) for s in held_out_scenarios]
    imit_res = [LoopGuardLangGraphRunner(policy=imitation_policy).run_scenario(s) for s in held_out_scenarios]
    out_res = [LoopGuardLangGraphRunner(policy=outcome_policy).run_scenario(s) for s in held_out_scenarios]

    unprot_m = compute_benchmark_metrics("unprotected_langgraph", unprot_res)
    rule_m = compute_benchmark_metrics("rule_based_langgraph", rule_res, baseline_wasted_calls=unprot_m.wasted_tool_calls)
    imit_m = compute_benchmark_metrics("rule_imitation_langgraph", imit_res, baseline_wasted_calls=unprot_m.wasted_tool_calls)
    out_m = compute_benchmark_metrics("outcome_supervised_langgraph", out_res, baseline_wasted_calls=unprot_m.wasted_tool_calls)

    summary: dict[str, Any] = {
        "held_out_examples": len(y_test),
        "rule_based_accuracy": round(rule_acc, 4),
        "rule_imitation_accuracy": round(imitation_acc, 4),
        "outcome_supervised_accuracy": round(outcome_acc, 4),
        "avg_inference_latency_ms": round(infer_ms, 4),
        "langgraph_benchmark": {
            "unprotected": unprot_m.model_dump(),
            "rule_based": rule_m.model_dump(),
            "rule_imitation": imit_m.model_dump(),
            "outcome_supervised": out_m.model_dump(),
        },
    }

    if include_adaption and os.environ.get("ADAPTION_API_KEY") and (
        os.environ.get("LOOPGUARD_ALLOW_HOSTED_POLICY", "false").strip().lower() in {"1", "true", "yes", "on"}
    ):
        # Evaluate AdaptionLLMPolicy on 1 seed across all 12 scenario families (12 tasks)
        adaption_scenarios = [generate_scenario(fam, seed=60) for fam in SCENARIO_FAMILIES]
        adaption_runner = LoopGuardLangGraphRunner(policy=AdaptionLLMPolicy(allow_hosted_inference=True))
        adapt_res = [adaption_runner.run_scenario(s) for s in adaption_scenarios]
        unprot_12 = compute_benchmark_metrics("unprotected_12", [LoopGuardLangGraphRunner(policy=None).run_scenario(s) for s in adaption_scenarios])
        adapt_m = compute_benchmark_metrics("adaption_llm_12", adapt_res, baseline_wasted_calls=unprot_12.wasted_tool_calls)
        summary["adaption_llm_12_tasks"] = adapt_m.model_dump()

    out_path = Path(results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Held-Out Test Set Evaluation (Outcome-Verified Labels) ===")
    print(f"Held-out examples             : {len(y_test)}")
    print(f"Rule-Based Accuracy           : {rule_acc:.4f}")
    print(f"Rule-Imitation Accuracy       : {imitation_acc:.4f}")
    print(f"Outcome-Supervised Accuracy   : {outcome_acc:.4f}")
    print(f"Avg Inference Latency         : {infer_ms:.4f} ms/example")
    print("\nOutcome-Supervised Classification Report:")
    print(classification_report(y_test, outcome_preds, zero_division=0))

    print(f"=== LangGraph Held-Out Runtime Benchmark ({len(held_out_scenarios)} tasks) ===")
    for label, m in [
        ("Unprotected", unprot_m),
        ("Rule-Based", rule_m),
        ("Rule-Imitation", imit_m),
        ("Outcome-Supervised", out_m),
    ]:
        print(
            f"  {label:<20} | TCR: {m.task_completion_rate:>6.2f}% | "
            f"RSR: {m.recovery_success_rate:>6.2f}% | "
            f"Wasted: {m.wasted_tool_calls:>3} | WCR: {str(m.wasted_call_reduction or '-'):>6}% | "
            f"FIR: {m.false_intervention_rate:>5.2f}%"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LoopGuard policies on held-out test data.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-path", type=str, default="models/loopguard_policy_v1.joblib")
    parser.add_argument("--imitation-path", type=str, default="models/loopguard_rule_imitation_v1.joblib")
    parser.add_argument("--results-out", type=str, default="benchmarks/results/p1_model_evaluation.json")
    parser.add_argument("--include-adaption", action="store_true")
    args = parser.parse_args()
    evaluate_held_out(
        args.data_dir,
        args.model_path,
        args.imitation_path,
        args.results_out,
        include_adaption=args.include_adaption,
    )


if __name__ == "__main__":
    main()
