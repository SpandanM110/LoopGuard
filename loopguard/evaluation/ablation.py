"""Benchmark and ablation suite comparing Unprotected, Rule-Based, Rule-Imitation, and Outcome-Supervised policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loopguard.adapters.langgraph_adapter import LoopGuardLangGraphRunner
from loopguard.evaluation.metrics import compute_benchmark_metrics
from loopguard.policy.model_policy import LearnedModelPolicy
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from simulator.unseen_scenarios import run_unseen_generalization_suite
from training.train import NUMERIC_COLS, load_jsonl_as_dataframe


def _sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _wilson_ci_95(successes: int, total: int) -> dict[str, float | str]:
    """Compute 95% Wilson score binomial confidence interval (in percentage)."""
    if total == 0:
        return {"method": "wilson_score_95", "rate_pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 0.0}
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return {
        "method": "wilson_score_95",
        "rate_pct": round(p * 100.0, 2),
        "ci95_low_pct": round(low, 2),
        "ci95_high_pct": round(high, 2),
    }


def _train_ablation_pipeline(
    X_train: pd.DataFrame,
    y_train: list[str],
    feature_cols: list[str],
    use_text: bool = True,
) -> Pipeline:
    transformers: list[tuple[str, Any, Any]] = [("num", StandardScaler(), feature_cols)]
    if use_text:
        transformers.insert(0, ("text", TfidfVectorizer(max_features=128, ngram_range=(1, 2)), "text"))

    preprocessor = ColumnTransformer(transformers=transformers, sparse_threshold=0.0)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=120, max_depth=6, learning_rate=0.08, random_state=42
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def run_benchmark_comparison(
    cases_per_family: int = 40,
    start_seed: int = 100,
    output_path: str | Path = "benchmarks/results/p2_400_benchmark.json",
) -> dict[str, Any]:
    """Run all 12 scenario families across Unprotected, Rule-Based, Rule-Imitation, and Outcome-Supervised."""
    scenarios = [
        generate_scenario(family, seed=seed)
        for family in SCENARIO_FAMILIES
        for seed in range(start_seed, start_seed + cases_per_family)
    ]

    runners = {
        "unprotected": LoopGuardLangGraphRunner(policy=None),
        "rule_based": LoopGuardLangGraphRunner(policy=RuleBasedPolicy()),
        "rule_imitation": LoopGuardLangGraphRunner(
            policy=LearnedModelPolicy("models/loopguard_rule_imitation_v1.joblib")
        ),
        "outcome_supervised": LoopGuardLangGraphRunner(
            policy=LearnedModelPolicy("models/loopguard_policy_v1.joblib")
        ),
    }

    runtimes: dict[str, float] = {}
    results_map: dict[str, list[Any]] = {}
    for name, runner in runners.items():
        t0 = time.perf_counter()
        results_map[name] = [runner.run_scenario(s) for s in scenarios]
        runtimes[name] = round(time.perf_counter() - t0, 2)

    unprot_m = compute_benchmark_metrics("unprotected_agent", results_map["unprotected"])
    baseline_wasted = unprot_m.wasted_tool_calls

    configs = {
        "unprotected": unprot_m.model_dump(),
        "rule_based": compute_benchmark_metrics(
            "rule_based_loopguard", results_map["rule_based"], baseline_wasted_calls=baseline_wasted
        ).model_dump(),
        "rule_imitation": compute_benchmark_metrics(
            "rule_imitation_loopguard", results_map["rule_imitation"], baseline_wasted_calls=baseline_wasted
        ).model_dump(),
        "outcome_supervised": compute_benchmark_metrics(
            "outcome_supervised_loopguard", results_map["outcome_supervised"], baseline_wasted_calls=baseline_wasted
        ).model_dump(),
    }

    # 95% Wilson score binomial confidence intervals for TCR
    ci_stats: dict[str, Any] = {}
    for name, res_list in results_map.items():
        comp = sum(1 for r in res_list if r.trajectory.completed)
        ci_stats[name] = {"tcr_wilson_95": _wilson_ci_95(comp, len(res_list))}

    # Unseen generalization suite (new tool names, schemas, and paraphrased tasks)
    unseen_summary: dict[str, Any] = {}
    for name, runner_obj in runners.items():
        u_res = run_unseen_generalization_suite(policy=runner_obj.policy, cases_per_family=10)
        total_u = len(u_res)
        comp_u = sum(1 for _, r in u_res if r.trajectory.completed)
        wasted_u = sum(r.wasted_calls for _, r in u_res)
        false_u = sum(len(r.outcomes) for sc, r in u_res if sc.is_legitimate_repetition)
        unseen_summary[name] = {
            "total_tasks": total_u,
            "completed": comp_u,
            "tcr_pct": round(comp_u / total_u * 100.0, 2) if total_u else 0.0,
            "tcr_wilson_95": _wilson_ci_95(comp_u, total_u),
            "wasted_calls": wasted_u,
            "false_interventions": false_u,
        }

    unseen_out = Path("benchmarks/results/unseen_generalization.json")
    unseen_out.parent.mkdir(parents=True, exist_ok=True)
    unseen_out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "total_tasks_per_config": 40,
                "configurations": unseen_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(scenarios),
        "scenario_families": len(SCENARIO_FAMILIES),
        "cases_per_family": cases_per_family,
        "seed_range": [start_seed, start_seed + cases_per_family - 1],
        "reproducibility": {
            "outcome_model_sha256": _sha256_file("models/loopguard_policy_v1.joblib"),
            "imitation_model_sha256": _sha256_file("models/loopguard_rule_imitation_v1.joblib"),
            "train_dataset_sha256": _sha256_file("data/train.jsonl"),
            "test_dataset_sha256": _sha256_file("data/test.jsonl"),
            "command": f"python -m loopguard.evaluation.ablation --cases-per-family {cases_per_family} --start-seed {start_seed}",
        },
        "runtimes_sec": runtimes,
        "confidence_intervals_95": ci_stats,
        "configurations": configs,
        "unseen_generalization": unseen_summary,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_studies(
    data_dir: str | Path = "data",
    output_path: str | Path = "benchmarks/results/p2_ablations.json",
) -> dict[str, Any]:
    """Run ablation studies on the outcome-supervised held-out test set."""
    base = Path(data_dir)
    X_train, y_train = load_jsonl_as_dataframe(base / "train.jsonl")
    X_test, y_test = load_jsonl_as_dataframe(base / "test.jsonl")

    raw_train = [json.loads(l) for l in (base / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_test = [json.loads(l) for l in (base / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    legit_mask = np.array(
        [
            r["scenario_family"] in ("legitimate_pagination", "productive_repetition", "polling_changing_state")
            for r in raw_test
        ]
    )

    def _fir_on_legit(preds: list[str]) -> float:
        legit_preds = [p for p, m in zip(preds, legit_mask) if m]
        if not legit_preds:
            return 0.0
        return round(sum(1 for p in legit_preds if p != "CONTINUE") / len(legit_preds) * 100.0, 2)

    outcome_policy = LearnedModelPolicy("models/loopguard_policy_v1.joblib")
    imitation_policy = LearnedModelPolicy("models/loopguard_rule_imitation_v1.joblib")
    outcome_preds = list(outcome_policy.pipeline.predict(X_test))
    imitation_preds = list(imitation_policy.pipeline.predict(X_test))

    rule_policy = RuleBasedPolicy()
    rule_preds = []
    for r in raw_test:
        from loopguard.schemas import Trajectory

        feats = ProgressFeatures.model_validate(r["features"])
        dummy_traj = Trajectory(task_id=r["task_id"], task=r["task"], max_budget=20)
        rule_preds.append(rule_policy.decide(r["task"], dummy_traj, feats, r["available_actions"]).action)

    # Repetition-only vs Repetition + Progress features
    rep_only_cols = ["repeated_action_count", "identical_argument_ratio", "identical_observation_ratio"]
    rep_only_pipe = _train_ablation_pipeline(X_train, y_train, rep_only_cols, use_text=False)
    rep_only_preds = list(rep_only_pipe.predict(X_test))

    # Without outcome counterexamples vs With outcome counterexamples
    no_ce_idx = [i for i, r in enumerate(raw_train) if r.get("label_source") != "counterfactual_counterexample"]
    X_no_ce = X_train.iloc[no_ce_idx].reset_index(drop=True)
    y_no_ce = [y_train[i] for i in no_ce_idx]
    no_ce_pipe = _train_ablation_pipeline(X_no_ce, y_no_ce, NUMERIC_COLS, use_text=True)
    no_ce_preds = list(no_ce_pipe.predict(X_test))

    ablations = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_examples": len(y_test),
        "studies": {
            "1_rule_vs_imitation_vs_outcome_supervised": {
                "rule_based_accuracy": round(float(accuracy_score(y_test, rule_preds)), 4),
                "rule_imitation_accuracy": round(float(accuracy_score(y_test, imitation_preds)), 4),
                "outcome_supervised_accuracy": round(float(accuracy_score(y_test, outcome_preds)), 4),
                "rule_based_fir_pct": _fir_on_legit(rule_preds),
                "outcome_supervised_fir_pct": _fir_on_legit(outcome_preds),
            },
            "2_repetition_only_vs_progress_features": {
                "repetition_only_accuracy": round(float(accuracy_score(y_test, rep_only_preds)), 4),
                "repetition_plus_progress_accuracy": round(float(accuracy_score(y_test, outcome_preds)), 4),
                "repetition_only_fir_pct": _fir_on_legit(rep_only_preds),
                "repetition_plus_progress_fir_pct": _fir_on_legit(outcome_preds),
            },
            "3_without_vs_with_outcome_counterexamples": {
                "without_counterexamples_accuracy": round(float(accuracy_score(y_test, no_ce_preds)), 4),
                "with_counterexamples_accuracy": round(float(accuracy_score(y_test, outcome_preds)), 4),
            },
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ablations, indent=2), encoding="utf-8")
    return ablations


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopGuard 12-family benchmark and ablations.")
    parser.add_argument("--cases-per-family", type=int, default=40)
    parser.add_argument("--start-seed", type=int, default=100)
    args = parser.parse_args()

    bench = run_benchmark_comparison(cases_per_family=args.cases_per_family, start_seed=args.start_seed)
    ab = run_ablation_studies()

    print(f"=== LoopGuard Benchmark ({bench['total_tasks']} tasks, {bench['scenario_families']} families) ===")
    for name, m in bench["configurations"].items():
        print(
            f"  {name:<20} | TCR: {m['task_completion_rate']:>6.2f}% | "
            f"RSR: {m['recovery_success_rate']:>6.2f}% | "
            f"SafeStop: {m['safe_termination_rate']:>6.2f}% | "
            f"Wasted: {m['wasted_tool_calls']:>4} | WCR: {str(m['wasted_call_reduction'] or '-'):>6}% | "
            f"FIR: {m['false_intervention_rate']:>5.2f}%"
        )
    print("\n=== Unseen Generalization Suite (40 tasks, new tools & schemas) ===")
    for name, u in bench["unseen_generalization"].items():
        print(
            f"  {name:<20} | TCR: {u['tcr_pct']:>6.2f}% ({u['completed']}/{u['total_tasks']}) | "
            f"Wasted: {u['wasted_calls']:>3} | FalseInt: {u['false_interventions']:>2}"
        )
    print("\n=== Ablation Studies ===")
    print(json.dumps(ab["studies"], indent=2))


if __name__ == "__main__":
    main()
