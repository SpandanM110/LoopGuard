"""Evaluate E0 (Rule-Based), E1 (Naive Heuristic), and E2 (Learned Model) on held-out test data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, classification_report

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.evaluation.metrics import compute_benchmark_metrics
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from training.train import load_jsonl_as_dataframe


def _naive_repetition_detector(feats: ProgressFeatures) -> str:
    """E1 baseline: naive loop detector without task-level progress awareness."""
    if feats.remaining_budget <= 0:
        return "STOP"
    if feats.repeated_action_count >= 1 or feats.same_tool_different_args_count >= 1:
        return "RETRY_MODIFIED"
    if feats.consecutive_errors > 0:
        return "STOP"
    return "CONTINUE"


def evaluate_held_out(
    data_dir: str | Path = "data",
    model_path: str | Path = "models/loopguard_policy_v1.joblib",
    results_out: str | Path = "benchmarks/results/p1_model_evaluation.json",
) -> dict[str, Any]:
    """Compare baselines and learned model on held-out test examples and LangGraph runs."""
    test_path = Path(data_dir) / "test.jsonl"
    X_test, y_test = load_jsonl_as_dataframe(test_path)

    raw_records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    naive_preds = [_naive_repetition_detector(ProgressFeatures.model_validate(r["features"])) for r in raw_records]
    naive_acc = float(accuracy_score(y_test, naive_preds))

    learned_policy = LearnedModelPolicy(model_path=model_path)
    t0 = time.perf_counter()
    learned_preds = list(learned_policy.pipeline.predict(X_test))
    infer_ms = (time.perf_counter() - t0) / max(1, len(X_test)) * 1000.0
    learned_acc = float(accuracy_score(y_test, learned_preds))

    # End-to-end LangGraph runtime evaluation on held-out seeds (76..92)
    held_out_scenarios = [
        generate_scenario(fam, seed=seed)
        for fam in SCENARIO_FAMILIES
        for seed in range(76, 86)
    ]

    unprotected_runner = LoopGuardLangGraphRunner(policy=None)
    rule_runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())
    learned_runner = LoopGuardLangGraphRunner(policy=learned_policy)

    unprot_res = [unprotected_runner.run_scenario(s) for s in held_out_scenarios]
    rule_res = [rule_runner.run_scenario(s) for s in held_out_scenarios]
    learned_res = [learned_runner.run_scenario(s) for s in held_out_scenarios]

    unprot_metrics = compute_benchmark_metrics("unprotected_langgraph", unprot_res)
    rule_metrics = compute_benchmark_metrics(
        "rule_based_langgraph", rule_res, baseline_wasted_calls=unprot_metrics.wasted_tool_calls
    )
    learned_metrics = compute_benchmark_metrics(
        "adaptive_learned_langgraph", learned_res, baseline_wasted_calls=unprot_metrics.wasted_tool_calls
    )

    summary = {
        "held_out_examples": len(y_test),
        "e1_naive_heuristic_accuracy": round(naive_acc, 4),
        "e2_learned_model_accuracy": round(learned_acc, 4),
        "avg_inference_latency_ms": round(infer_ms, 4),
        "langgraph_benchmark": {
            "unprotected": unprot_metrics.model_dump(),
            "rule_based": rule_metrics.model_dump(),
            "adaptive_learned": learned_metrics.model_dump(),
        },
    }

    out_path = Path(results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Held-Out Test Set Evaluation ===")
    print(f"Held-out examples: {len(y_test)}")
    print(f"E1 Naive Loop Detector Accuracy : {naive_acc:.4f}")
    print(f"E2 Learned Policy Accuracy      : {learned_acc:.4f}")
    print(f"Avg Inference Latency           : {infer_ms:.4f} ms/example")
    print("\nLearned Policy Classification Report:")
    print(classification_report(y_test, learned_preds, zero_division=0))

    print("=== LangGraph Held-Out Runtime Benchmark (80 tasks) ===")
    for label, m in [
        ("Unprotected", unprot_metrics),
        ("Rule-Based", rule_metrics),
        ("Adaptive Learned", learned_metrics),
    ]:
        print(
            f"  {label:<18} | TCR: {m.task_completion_rate:>6.2f}% | "
            f"Wasted: {m.wasted_tool_calls:>3} | WCR: {str(m.wasted_call_reduction or '-'):>6}% | "
            f"FIR: {m.false_intervention_rate:>5.2f}%"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LoopGuard policies on held-out test data.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-path", type=str, default="models/loopguard_policy_v1.joblib")
    parser.add_argument("--results-out", type=str, default="benchmarks/results/p1_model_evaluation.json")
    args = parser.parse_args()
    evaluate_held_out(args.data_dir, args.model_path, args.results_out)


if __name__ == "__main__":
    main()
