"""Benchmark and ablation suite comparing Unprotected, Rule-Based, Rule-Imitation, and Outcome-Supervised policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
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


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _bootstrap_mean_ci_95(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(np.mean(arr)), 2), "ci95_low": round(float(low), 2), "ci95_high": round(float(high), 2)}


def audit_dataset_leakage(
    data_dir: str | Path = "data",
    output_path: str | Path = "benchmarks/results/dataset_audit.json",
    eval_seed_range: tuple[int, int] = (100, 139),
) -> dict[str, Any]:
    """Audit counterfactual dataset split isolation, family/label balance, and eval-seed separation (AI-06/BM-07)."""
    base = Path(data_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    split_groups: dict[str, set[str]] = {}
    task_texts: dict[str, set[str]] = {}
    split_stats: dict[str, Any] = {}

    for split in ("train", "validation", "test"):
        path = base / f"{split}.jsonl"
        recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
        splits[split] = recs
        split_groups[split] = {str(r.get("split_group", "")) for r in recs}
        task_texts[split] = {str(r.get("task", "")) for r in recs}
        split_stats[split] = {
            "count": len(recs),
            "unique_groups": len(split_groups[split]),
            "action_distribution": dict(Counter(str(r.get("target_action")) for r in recs)),
            "family_distribution": dict(Counter(str(r.get("scenario_family")) for r in recs)),
            "label_sources": dict(Counter(str(r.get("label_source")) for r in recs)),
        }

    eval_groups = {f"seed_{s:03d}" for s in range(eval_seed_range[0], eval_seed_range[1] + 1)}
    train_eval_overlap = sorted((split_groups["train"] | split_groups["validation"]) & eval_groups)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head_sha(),
        "splits": split_stats,
        "disjointness_checks": {
            "train_val_group_overlap": len(split_groups["train"] & split_groups["validation"]),
            "train_test_group_overlap": len(split_groups["train"] & split_groups["test"]),
            "val_test_group_overlap": len(split_groups["validation"] & split_groups["test"]),
            "train_test_task_text_overlap": len(task_texts["train"] & task_texts["test"]),
            "benchmark_seed_overlap_count": len(train_eval_overlap),
            "benchmark_seed_overlap_groups": train_eval_overlap,
        },
        "limitations": (
            "Dataset records originate from simulator counterfactual rollouts; "
            "ASK_HUMAN appears primarily in high_risk_ambiguity and REPLAN primarily in multi_tool_cascading_failure."
        ),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _cluster_bootstrap_ci_95(
    results: list[Any],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | str]:
    """Cluster-aware 95% bootstrap CI resampling scenario-family clusters."""
    from collections import defaultdict

    clusters: dict[str, list[float]] = defaultdict(list)
    for r in results:
        clusters[r.scenario.scenario_family].append(100.0 if r.trajectory.completed else 0.0)
    fam_keys = list(clusters.keys())
    if not fam_keys:
        return {"method": "cluster_bootstrap_95", "ci95_low_pct": 0.0, "ci95_high_pct": 0.0}

    rng = np.random.default_rng(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sampled_fams = rng.choice(fam_keys, size=len(fam_keys), replace=True)
        vals = [v for f in sampled_fams for v in clusters[str(f)]]
        boot_means.append(float(np.mean(vals)))
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "method": "cluster_bootstrap_95_by_family",
        "n_clusters": len(fam_keys),
        "n_boot": n_boot,
        "ci95_low_pct": round(float(low), 2),
        "ci95_high_pct": round(float(high), 2),
    }


def _paired_tcr_diff(results_a: list[Any], results_b: list[Any]) -> dict[str, Any]:
    """Paired comparison between policy A (outcome_supervised) and policy B (rule_based)."""
    both_pass = 0
    only_a = 0
    only_b = 0
    both_fail = 0
    for ra, rb in zip(results_a, results_b, strict=True):
        ca = ra.trajectory.completed
        cb = rb.trajectory.completed
        if ca and cb:
            both_pass += 1
        elif ca and not cb:
            only_a += 1
        elif not ca and cb:
            only_b += 1
        else:
            both_fail += 1
    n = len(results_a)
    diff_pp = round((only_a - only_b) / n * 100.0, 2) if n else 0.0
    return {
        "total_paired_tasks": n,
        "both_pass": both_pass,
        "only_outcome_supervised_pass": only_a,
        "only_rule_based_pass": only_b,
        "both_fail": both_fail,
        "paired_tcr_diff_pp": diff_pp,
    }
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
    output_path: str | Path = "benchmarks/results/p2_480_benchmark.json",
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

    # 95% Wilson score + cluster-aware bootstrap CIs for TCR and wasted calls + ASK_HUMAN rate (BM-05/BM-08)
    ci_stats: dict[str, Any] = {}
    extended_rates: dict[str, Any] = {}
    for name, res_list in results_map.items():
        comp = sum(1 for r in res_list if r.trajectory.completed)
        rec_opps = sum(len(r.outcomes) for r in res_list)
        ask_human_cnt = sum(1 for r in res_list for iv in r.trajectory.interventions if iv.get("action") == "ASK_HUMAN")
        wasted_per_task = [float(r.wasted_calls) for r in res_list]
        ci_stats[name] = {
            "tcr_wilson_95": _wilson_ci_95(comp, len(res_list)),
            "tcr_cluster_bootstrap_95": _cluster_bootstrap_ci_95(res_list),
            "total_wasted_mean_ci_95": _bootstrap_mean_ci_95(wasted_per_task),
        }
        extended_rates[name] = {
            "total_interventions": rec_opps,
            "ask_human_interventions": ask_human_cnt,
            "ask_human_rate_pct": round(ask_human_cnt / max(1, len(res_list)) * 100.0, 2),
        }
    paired_comparison = _paired_tcr_diff(results_map["outcome_supervised"], results_map["rule_based"])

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
            "git_commit": _git_head_sha(),
            "outcome_model_sha256": _sha256_file("models/loopguard_policy_v1.joblib"),
            "imitation_model_sha256": _sha256_file("models/loopguard_rule_imitation_v1.joblib"),
            "train_dataset_sha256": _sha256_file("data/train.jsonl"),
            "validation_dataset_sha256": _sha256_file("data/validation.jsonl"),
            "test_dataset_sha256": _sha256_file("data/test.jsonl"),
            "command": f"python -m loopguard.evaluation.ablation --cases-per-family {cases_per_family} --start-seed {start_seed}",
        },
        "runtimes_sec": runtimes,
        "confidence_intervals_95": ci_stats,
        "extended_rates": extended_rates,
        "paired_comparison_outcome_vs_rule": paired_comparison,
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

    raw_train = [json.loads(line) for line in (base / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_test = [json.loads(line) for line in (base / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    legit_mask = np.array(
        [
            r["scenario_family"] in ("legitimate_pagination", "productive_repetition", "polling_changing_state")
            for r in raw_test
        ]
    )

    def _fir_on_legit(preds: list[str]) -> float:
        legit_preds = [p for p, m in zip(preds, legit_mask, strict=True) if m]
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


def run_leave_two_families_out(
    data_dir: str | Path = "data",
    held_out_families: tuple[str, str] = ("delayed_recovery_retry", "polling_changing_state"),
    output_path: str | Path = "benchmarks/results/leave_family_out.json",
) -> dict[str, Any]:
    """Train on 10 scenario families and evaluate on 2 genuinely held-out families."""
    base = Path(data_dir)
    raw_train = [json.loads(line) for line in (base / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_test = [json.loads(line) for line in (base / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    X_train_all, y_train_all = load_jsonl_as_dataframe(base / "train.jsonl")
    X_test_all, y_test_all = load_jsonl_as_dataframe(base / "test.jsonl")

    keep_train = [i for i, r in enumerate(raw_train) if r["scenario_family"] not in held_out_families]
    keep_test = [i for i, r in enumerate(raw_test) if r["scenario_family"] in held_out_families]

    X_tr = X_train_all.iloc[keep_train].reset_index(drop=True)
    y_tr = [y_train_all[i] for i in keep_train]
    X_te = X_test_all.iloc[keep_test].reset_index(drop=True)
    y_te = [y_test_all[i] for i in keep_test]

    pipe = _train_ablation_pipeline(X_tr, y_tr, NUMERIC_COLS, use_text=True)
    preds = list(pipe.predict(X_te))
    acc = round(float(accuracy_score(y_te, preds)), 4)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "held_out_families": list(held_out_families),
        "train_examples_10_families": len(y_tr),
        "test_examples_2_held_out_families": len(y_te),
        "cross_family_accuracy": acc,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopGuard 12-family benchmark and ablations.")
    parser.add_argument("--cases-per-family", type=int, default=40)
    parser.add_argument("--start-seed", type=int, default=100)
    args = parser.parse_args()

    bench = run_benchmark_comparison(cases_per_family=args.cases_per_family, start_seed=args.start_seed)
    ab = run_ablation_studies()
    lfo = run_leave_two_families_out()
    ds_audit = audit_dataset_leakage(eval_seed_range=(args.start_seed, args.start_seed + args.cases_per_family - 1))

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
    print("\n=== Leave-Two-Families-Out Cross-Family Evaluation ===")
    print(json.dumps(lfo, indent=2))
    print("\n=== Counterfactual Dataset Leakage & Balance Audit ===")
    print(json.dumps(ds_audit["disjointness_checks"], indent=2))


if __name__ == "__main__":
    main()
