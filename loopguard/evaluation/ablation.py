"""P2 400-case benchmark and 5 ablation studies for LoopGuard."""

from __future__ import annotations

import argparse
import json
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
from training.train import NUMERIC_COLS, load_jsonl_as_dataframe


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


def run_400_case_benchmark(
    cases_per_family: int = 50,
    start_seed: int = 100,
    output_path: str | Path = "benchmarks/results/p2_400_benchmark.json",
) -> dict[str, Any]:
    """Run 400-case evaluation (50 cases x 8 families) across all 3 configurations."""
    scenarios = [
        generate_scenario(family, seed=seed)
        for family in SCENARIO_FAMILIES
        for seed in range(start_seed, start_seed + cases_per_family)
    ]

    unprot_runner = LoopGuardLangGraphRunner(policy=None)
    rule_runner = LoopGuardLangGraphRunner(policy=RuleBasedPolicy())
    learned_runner = LoopGuardLangGraphRunner(policy=LearnedModelPolicy())

    t0 = time.perf_counter()
    unprot_res = [unprot_runner.run_scenario(s) for s in scenarios]
    unprot_sec = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    rule_res = [rule_runner.run_scenario(s) for s in scenarios]
    rule_sec = round(time.perf_counter() - t1, 2)

    t2 = time.perf_counter()
    learned_res = [learned_runner.run_scenario(s) for s in scenarios]
    learned_sec = round(time.perf_counter() - t2, 2)

    unprot_m = compute_benchmark_metrics("unprotected_agent", unprot_res)
    rule_m = compute_benchmark_metrics(
        "rule_based_loopguard", rule_res, baseline_wasted_calls=unprot_m.wasted_tool_calls
    )
    learned_m = compute_benchmark_metrics(
        "adaptive_loopguard", learned_res, baseline_wasted_calls=unprot_m.wasted_tool_calls
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(scenarios),
        "cases_per_family": cases_per_family,
        "seed_range": [start_seed, start_seed + cases_per_family - 1],
        "runtimes_sec": {
            "unprotected": unprot_sec,
            "rule_based": rule_sec,
            "adaptive_learned": learned_sec,
        },
        "configurations": {
            "unprotected": unprot_m.model_dump(),
            "rule_based": rule_m.model_dump(),
            "adaptive_learned": learned_m.model_dump(),
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_studies(
    data_dir: str | Path = "data",
    output_path: str | Path = "benchmarks/results/p2_ablations.json",
) -> dict[str, Any]:
    """Run the 5 ablation studies specified in Section 11.6."""
    base = Path(data_dir)
    X_train, y_train = load_jsonl_as_dataframe(base / "train.jsonl")
    X_test, y_test = load_jsonl_as_dataframe(base / "test.jsonl")

    raw_train = [json.loads(l) for l in (base / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_test = [json.loads(l) for l in (base / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Identify legitimate-repetition test indices for FIR measurement
    legit_test_mask = np.array(
        [r["scenario_family"] in ("legitimate_pagination", "productive_repetition") for r in raw_test]
    )

    def _fir_on_legit(preds: list[str]) -> float:
        legit_preds = [p for p, m in zip(preds, legit_test_mask) if m]
        if not legit_preds:
            return 0.0
        false_int = sum(1 for p in legit_preds if p != "CONTINUE")
        return round(false_int / len(legit_preds) * 100.0, 2)

    # Ablation 1 & 2: Rule-based vs Naive vs Full Learned Model
    learned_full = LearnedModelPolicy()
    full_preds = list(learned_full.pipeline.predict(X_test))

    rule_policy = RuleBasedPolicy()
    rule_preds = []
    for r in raw_test:
        from loopguard.schemas import Trajectory

        feats = ProgressFeatures.model_validate(r["features"])
        dummy_traj = Trajectory(task_id=r["task_id"], task=r["task"], max_budget=20)
        rule_preds.append(rule_policy.decide(r["task"], dummy_traj, feats, r["available_actions"]).action)

    # Ablation 3: Repetition-only features vs Repetition + Progress features
    rep_only_cols = ["repeated_action_count", "identical_argument_ratio", "identical_observation_ratio"]
    rep_only_pipe = _train_ablation_pipeline(X_train, y_train, rep_only_cols, use_text=False)
    rep_only_preds = list(rep_only_pipe.predict(X_test))

    # Ablation 4: Without hard negatives vs With hard negatives
    non_hn_idx = [i for i, r in enumerate(raw_train) if r.get("label_source") != "simulator_hard_negative"]
    X_no_hn = X_train.iloc[non_hn_idx].reset_index(drop=True)
    y_no_hn = [y_train[i] for i in non_hn_idx]
    no_hn_pipe = _train_ablation_pipeline(X_no_hn, y_no_hn, NUMERIC_COLS, use_text=True)
    no_hn_preds = list(no_hn_pipe.predict(X_test))

    # Ablation 5: Without outcome-verified filtering (simulated 15% label noise) vs Outcome-verified
    rng = np.random.default_rng(42)
    classes = sorted(set(y_train))
    noisy_y = list(y_train)
    flip_idx = rng.choice(len(noisy_y), size=int(0.15 * len(noisy_y)), replace=False)
    for idx in flip_idx:
        noisy_y[idx] = str(rng.choice([c for c in classes if c != noisy_y[idx]]))
    noisy_pipe = _train_ablation_pipeline(X_train, noisy_y, NUMERIC_COLS, use_text=True)
    noisy_preds = list(noisy_pipe.predict(X_test))

    ablations = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_examples": len(y_test),
        "studies": {
            "1_rule_vs_learned": {
                "rule_based_accuracy": round(float(accuracy_score(y_test, rule_preds)), 4),
                "learned_accuracy": round(float(accuracy_score(y_test, full_preds)), 4),
                "rule_based_fir_pct": _fir_on_legit(rule_preds),
                "learned_fir_pct": _fir_on_legit(full_preds),
            },
            "2_repetition_only_vs_progress_features": {
                "repetition_only_accuracy": round(float(accuracy_score(y_test, rep_only_preds)), 4),
                "repetition_plus_progress_accuracy": round(float(accuracy_score(y_test, full_preds)), 4),
                "repetition_only_fir_pct": _fir_on_legit(rep_only_preds),
                "repetition_plus_progress_fir_pct": _fir_on_legit(full_preds),
            },
            "3_without_vs_with_hard_negatives": {
                "without_hard_negatives_accuracy": round(float(accuracy_score(y_test, no_hn_preds)), 4),
                "with_hard_negatives_accuracy": round(float(accuracy_score(y_test, full_preds)), 4),
                "without_hard_negatives_fir_pct": _fir_on_legit(no_hn_preds),
                "with_hard_negatives_fir_pct": _fir_on_legit(full_preds),
            },
            "4_noisy_vs_outcome_verified_labels": {
                "noisy_labels_accuracy": round(float(accuracy_score(y_test, noisy_preds)), 4),
                "outcome_verified_accuracy": round(float(accuracy_score(y_test, full_preds)), 4),
            },
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ablations, indent=2), encoding="utf-8")
    return ablations


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopGuard P2 400-case benchmark and ablations.")
    parser.add_argument("--cases-per-family", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=100)
    args = parser.parse_args()

    bench = run_400_case_benchmark(cases_per_family=args.cases_per_family, start_seed=args.start_seed)
    ab = run_ablation_studies()

    print("=== P2 400-Case Benchmark ===")
    for name, m in bench["configurations"].items():
        print(
            f"  {name:<18} | TCR: {m['task_completion_rate']:>6.2f}% | "
            f"Wasted: {m['wasted_tool_calls']:>4} | WCR: {str(m['wasted_call_reduction'] or '-'):>6}% | "
            f"FIR: {m['false_intervention_rate']:>5.2f}%"
        )
    print("\n=== P2 Ablation Studies ===")
    print(json.dumps(ab["studies"], indent=2))


if __name__ == "__main__":
    main()
