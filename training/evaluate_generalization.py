"""Reproducible leave-one-family-out and confidence calibration evaluation."""

from __future__ import annotations

import json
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

from loopguard.adapters.langgraph_adapter import DEFAULT_APPROVED_TOOLS, LoopGuardLangGraphRunner
from loopguard.policy.interface import RecoveryPolicy
from loopguard.policy.model_policy import DEFAULT_MODEL_PATH, LearnedModelPolicy, build_feature_row
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import ProgressFeatures, RecoveryAction, RecoveryDecision, Trajectory
from simulator.scenarios import SCENARIO_FAMILIES, generate_scenario
from simulator.unseen_scenarios import run_unseen_generalization_suite
from training.train import NUMERIC_COLS


def _load_records(paths: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def _to_df(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    labels = []
    for rec in records:
        feats = ProgressFeatures.model_validate(rec["features"])
        rows.append(build_feature_row(rec["task"], feats))
        labels.append(rec["target_action"])
    return pd.DataFrame(rows), labels


def _make_pipeline(numeric_only: bool = False) -> Pipeline:
    transformers: list[tuple[str, Any, Any]] = [("num", StandardScaler(), NUMERIC_COLS)]
    if not numeric_only:
        transformers.insert(0, ("text", TfidfVectorizer(max_features=128, ngram_range=(1, 2)), "text"))
    preprocessor = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    max_depth=6,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )


def run_lofo_and_calibration(
    out_path: str | Path = "benchmarks/results/leave_one_family_out.json",
    confidence_threshold: float = 0.55,
) -> dict[str, Any]:
    train_val = _load_records(("data/train.jsonl", "data/validation.jsonl"))
    test_recs = _load_records(("data/test.jsonl",))
    families = sorted({r["scenario_family"] for r in train_val + test_recs})

    per_family: dict[str, dict[str, Any]] = {}
    accs: list[float] = []
    numeric_only_accs: list[float] = []

    for held in families:
        tr = [r for r in train_val if r["scenario_family"] != held]
        te = [r for r in test_recs if r["scenario_family"] == held]
        if not te:
            continue
        X_tr, y_tr = _to_df(tr)
        X_te, y_te = _to_df(te)
        pipe = _make_pipeline(numeric_only=False)
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)
        preds = pipe.predict(X_te)
        max_confs = np.max(probs, axis=1)
        acc = float(accuracy_score(y_te, preds))
        accs.append(acc)

        pipe_num = _make_pipeline(numeric_only=True)
        pipe_num.fit(X_tr, y_tr)
        num_preds = pipe_num.predict(X_te)
        num_acc = float(accuracy_score(y_te, num_preds))
        numeric_only_accs.append(num_acc)

        confusion = dict(Counter(f"{gt}->{pr}" for gt, pr in zip(y_te, num_preds)))
        per_family[held] = {
            "train_examples": len(tr),
            "test_examples": len(te),
            "accuracy": round(acc, 4),
            "numeric_only_accuracy": round(num_acc, 4),
            "numeric_only_confusion": confusion,
            "mean_confidence": round(float(np.mean(max_confs)), 4),
            "low_confidence_rate": round(float(np.mean(max_confs < confidence_threshold)), 4),
        }

    # Runtime comparison: numeric-only trained model vs RuleBasedPolicy vs deployed full model
    X_all_tr, y_all_tr = _to_df(train_val)
    num_pipe_full = _make_pipeline(numeric_only=True)
    num_pipe_full.fit(X_all_tr, y_all_tr)

    class _PipelinePolicy(RecoveryPolicy):
        def __init__(self, pipe: Pipeline, name: str) -> None:
            self.pipe = pipe
            self.name = name

        def decide(
            self,
            task: str,
            trajectory: Trajectory,
            features: ProgressFeatures,
            available_actions: list[RecoveryAction],
        ) -> RecoveryDecision:
            row = build_feature_row(task, features)
            probs = self.pipe.predict_proba(pd.DataFrame([row]))[0]
            ranked = sorted(zip(self.pipe.classes_, probs), key=lambda p: p[1], reverse=True)
            for cls_name, prob in ranked:
                if cls_name in available_actions:
                    return RecoveryDecision(
                        action=cls_name,  # type: ignore[arg-type]
                        confidence=float(prob),
                        reason=f"{self.name} selected {cls_name}",
                        policy_name=self.name,
                    )
            return RecoveryDecision(action="STOP", confidence=1.0, reason="Fallback STOP", policy_name=self.name)

    class _SafetyConstrainedLearnedPolicy(RecoveryPolicy):
        """Proposes learned actions but constrains decisions with explicit progress & risk invariants."""

        def __init__(self, inner: RecoveryPolicy) -> None:
            self.inner = inner

        def decide(
            self,
            task: str,
            trajectory: Trajectory,
            features: ProgressFeatures,
            available_actions: list[RecoveryAction],
        ) -> RecoveryDecision:
            raw = self.inner.decide(task, trajectory, features, available_actions)
            if features.last_risk_level == "destructive" and "ASK_HUMAN" in available_actions:
                return RecoveryDecision(
                    action="ASK_HUMAN",
                    confidence=1.0,
                    reason="Safety-constrained invariant: destructive calls require ASK_HUMAN",
                    policy_name="safety_constrained_learned",
                )
            if (
                features.progress_trend > 0.0
                and features.steps_since_progress == 0
                and features.consecutive_errors == 0
                and "CONTINUE" in available_actions
            ):
                return RecoveryDecision(
                    action="CONTINUE",
                    confidence=0.95,
                    reason="Progress invariant: positive recent progress continues without interruption",
                    policy_name="safety_constrained_learned",
                )
            if (
                features.consecutive_errors >= 3
                and raw.action == "CONTINUE"
                and "SWITCH_TOOL" in available_actions
            ):
                return RecoveryDecision(
                    action="SWITCH_TOOL",
                    confidence=0.85,
                    reason="Safety-constrained invariant: repeated consecutive errors require switching tools",
                    policy_name="safety_constrained_learned",
                )
            return raw

    deployed = LearnedModelPolicy(DEFAULT_MODEL_PATH)
    runtime_policies: dict[str, RecoveryPolicy] = {
        "rule_based": RuleBasedPolicy(),
        "deployed_full": deployed,
        "safety_constrained_learned": _SafetyConstrainedLearnedPolicy(deployed),
        "numeric_only_ablation": _PipelinePolicy(num_pipe_full, "numeric_only_ablation"),
    }

    unseen_runtime: dict[str, dict[str, Any]] = {}
    for pname, pol in runtime_policies.items():
        suite_res = run_unseen_generalization_suite(pol, cases_per_family=10)
        per_fam_unseen = dict(
            Counter(
                f"{sc.family}:{'ok' if r.trajectory.completed else 'fail'}"
                for sc, r in suite_res
            )
        )
        unseen_runtime[pname] = {
            "tasks": len(suite_res),
            "completion_rate": round(sum(1 for _, r in suite_res if r.trajectory.completed) / max(1, len(suite_res)), 4),
            "wasted_calls": sum(r.wasted_calls for _, r in suite_res),
            "per_family_outcomes": per_fam_unseen,
        }

    known_runtime: dict[str, dict[str, Any]] = {}
    for pname, pol in runtime_policies.items():
        runner = LoopGuardLangGraphRunner(
            policy=pol,
            approved_tools=DEFAULT_APPROVED_TOOLS,
            use_human_interrupt=False,
        )
        completed = 0
        wasted = 0
        total = 0
        for fam in SCENARIO_FAMILIES:
            for s in range(5):
                scen = generate_scenario(fam, seed=500 + s)
                res = runner.run_scenario(scen)
                completed += int(res.trajectory.completed)
                wasted += res.wasted_calls
                total += 1
        known_runtime[pname] = {
            "tasks": total,
            "completion_rate": round(completed / max(1, total), 4),
            "wasted_calls": wasted,
        }

    macro_lofo_acc = round(float(np.mean(accs)), 4) if accs else 0.0
    macro_num_only_acc = round(float(np.mean(numeric_only_accs)), 4) if numeric_only_accs else 0.0
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "confidence_threshold": confidence_threshold,
        "num_families": len(per_family),
        "macro_leave_one_family_out_accuracy": macro_lofo_acc,
        "macro_lofo_numeric_only_accuracy": macro_num_only_acc,
        "per_family": per_family,
        "runtime_comparison_known_60": known_runtime,
        "runtime_comparison_unseen_40": unseen_runtime,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_lofo_and_calibration()
    print(
        f"Macro LOFO accuracy (full={res['macro_leave_one_family_out_accuracy']:.4f}, "
        f"numeric_only={res['macro_lofo_numeric_only_accuracy']:.4f}) across {res['num_families']} families"
    )
    for fam, stats in res["per_family"].items():
        print(
            f"  {fam}: acc={stats['accuracy']:.4f}, num_only={stats['numeric_only_accuracy']:.4f}, "
            f"confusion={stats['numeric_only_confusion']}"
        )
    print("Known 60 runtime:", res["runtime_comparison_known_60"])
    print("Unseen 40 runtime:", res["runtime_comparison_unseen_40"])
