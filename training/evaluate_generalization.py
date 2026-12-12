"""Reproducible leave-one-family-out and confidence calibration evaluation."""

from __future__ import annotations

import hashlib
import json
import subprocess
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


DOMAIN_AGNOSTIC_COLS = NUMERIC_COLS + ["has_error", "is_transient_error", "stagnation_ratio"]


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _compute_calibration_metrics(
    y_true: list[str],
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute multiclass Brier score and Expected Calibration Error (ECE) safely even with unseen classes."""
    if len(y_true) == 0:
        return {"brier_score": 0.0, "ece": 0.0}
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    all_probs = np.zeros((len(y_true), len(classes)), dtype=float)
    all_probs[:, :] = probs
    sq_errs: list[float] = []
    correct_flags: list[float] = []
    confs: list[float] = []
    for i, label in enumerate(y_true):
        p_vec = all_probs[i]
        pred_idx = int(np.argmax(p_vec))
        confs.append(float(np.max(p_vec)))
        true_idx = cls_to_idx.get(label)
        if true_idx is None:
            sq_errs.append(float(np.sum(p_vec ** 2) + 1.0))
            correct_flags.append(0.0)
        else:
            one_hot = np.zeros(len(classes), dtype=float)
            one_hot[true_idx] = 1.0
            sq_errs.append(float(np.sum((p_vec - one_hot) ** 2)))
            correct_flags.append(1.0 if pred_idx == true_idx else 0.0)
    confs_arr = np.array(confs, dtype=float)
    corr_arr = np.array(correct_flags, dtype=float)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b_idx in range(n_bins):
        b0, b1 = bins[b_idx], bins[b_idx + 1]
        mask = (confs_arr >= b0) & (confs_arr <= b1) if b_idx == 0 else (confs_arr > b0) & (confs_arr <= b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(corr_arr[mask])) - float(np.mean(confs_arr[mask])))
    return {"brier_score": round(float(np.mean(sq_errs)), 4), "ece": round(float(ece), 4)}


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
        row = build_feature_row(rec["task"], feats)
        err_str = str(feats.last_error or "").lower()
        row["has_error"] = int(feats.last_error is not None)
        row["is_transient_error"] = int(
            any(k in err_str for k in ("429", "timeout", "transient", "rate", "tempor", "503"))
        )
        row["stagnation_ratio"] = round(
            float(feats.steps_since_progress) / max(1.0, float(feats.remaining_budget + feats.steps_since_progress)),
            4,
        )
        rows.append(row)
        labels.append(rec["target_action"])
    return pd.DataFrame(rows), labels


def _make_pipeline(numeric_only: bool = False, *, cols: list[str] | None = None, seed: int = 42) -> Pipeline:
    num_cols = cols or NUMERIC_COLS
    transformers: list[tuple[str, Any, Any]] = [("num", StandardScaler(), num_cols)]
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
                    random_state=seed,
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
    domain_agnostic_accs: list[float] = []
    full_eces: list[float] = []
    num_eces: list[float] = []
    ag_eces: list[float] = []

    split_cache: dict[str, tuple[pd.DataFrame, list[str], pd.DataFrame, list[str], np.ndarray]] = {}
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
        full_cal = _compute_calibration_metrics(y_te, probs, list(pipe.classes_))
        full_eces.append(full_cal["ece"])

        pipe_num = _make_pipeline(numeric_only=True)
        pipe_num.fit(X_tr, y_tr)
        num_probs = pipe_num.predict_proba(X_te)
        num_preds = pipe_num.predict(X_te)
        num_acc = float(accuracy_score(y_te, num_preds))
        numeric_only_accs.append(num_acc)
        num_cal = _compute_calibration_metrics(y_te, num_probs, list(pipe_num.classes_))
        num_eces.append(num_cal["ece"])

        fam_counts = Counter(r["scenario_family"] for r in tr)
        sw = np.array([1.0 / fam_counts[r["scenario_family"]] for r in tr], dtype=float)
        sw *= len(sw) / sw.sum()
        split_cache[held] = (X_tr, y_tr, X_te, y_te, sw)
        pipe_ag = _make_pipeline(numeric_only=True, cols=DOMAIN_AGNOSTIC_COLS)
        pipe_ag.fit(X_tr, y_tr, classifier__sample_weight=sw)
        ag_probs = pipe_ag.predict_proba(X_te)
        ag_preds = pipe_ag.predict(X_te)
        ag_acc = float(accuracy_score(y_te, ag_preds))
        domain_agnostic_accs.append(ag_acc)
        ag_cal = _compute_calibration_metrics(y_te, ag_probs, list(pipe_ag.classes_))
        ag_eces.append(ag_cal["ece"])

        confusion = dict(Counter(f"{gt}->{pr}" for gt, pr in zip(y_te, num_preds, strict=True)))
        per_family[held] = {
            "train_examples": len(tr),
            "test_examples": len(te),
            "accuracy": round(acc, 4),
            "numeric_only_accuracy": round(num_acc, 4),
            "domain_agnostic_balanced_accuracy": round(ag_acc, 4),
            "numeric_only_confusion": confusion,
            "mean_confidence": round(float(np.mean(max_confs)), 4),
            "low_confidence_rate": round(float(np.mean(max_confs < confidence_threshold)), 4),
            "full_brier": full_cal["brier_score"],
            "full_ece": full_cal["ece"],
            "numeric_only_brier": num_cal["brier_score"],
            "numeric_only_ece": num_cal["ece"],
            "domain_agnostic_brier": ag_cal["brier_score"],
            "domain_agnostic_ece": ag_cal["ece"],
        }

    # In-distribution calibration check on full test split
    X_all_tr, y_all_tr = _to_df(train_val)
    X_all_te, y_all_te = _to_df(test_recs)
    deployed = LearnedModelPolicy(DEFAULT_MODEL_PATH)
    id_probs = deployed.pipeline.predict_proba(X_all_te)
    id_calibration = _compute_calibration_metrics(y_all_te, id_probs, list(deployed.pipeline.classes_))

    # Multi-seed stability check on ID test split + 3-seed LOFO stability check (reusing seed=42 from primary loop)
    eval_seeds = [42, 101, 202]
    multi_seed_val: dict[str, list[float]] = {"full": [], "numeric_only": [], "domain_agnostic_balanced": []}
    for seed in eval_seeds:
        p_full = _make_pipeline(numeric_only=False, seed=seed).fit(X_all_tr, y_all_tr)
        p_num = _make_pipeline(numeric_only=True, seed=seed).fit(X_all_tr, y_all_tr)
        p_ag = _make_pipeline(numeric_only=True, cols=DOMAIN_AGNOSTIC_COLS, seed=seed).fit(X_all_tr, y_all_tr)
        multi_seed_val["full"].append(round(float(accuracy_score(y_all_te, p_full.predict(X_all_te))), 4))
        multi_seed_val["numeric_only"].append(round(float(accuracy_score(y_all_te, p_num.predict(X_all_te))), 4))
        multi_seed_val["domain_agnostic_balanced"].append(round(float(accuracy_score(y_all_te, p_ag.predict(X_all_te))), 4))

    multi_seed_lofo: dict[str, dict[str, list[float]]] = {
        "full": {"acc": [round(float(np.mean(accs)), 4)], "ece": [round(float(np.mean(full_eces)), 4)]},
        "numeric_only": {"acc": [round(float(np.mean(numeric_only_accs)), 4)], "ece": [round(float(np.mean(num_eces)), 4)]},
        "domain_agnostic_balanced": {"acc": [round(float(np.mean(domain_agnostic_accs)), 4)], "ece": [round(float(np.mean(ag_eces)), 4)]},
    }
    for seed in eval_seeds[1:]:
        s_accs_full, s_accs_num, s_accs_ag = [], [], []
        s_eces_full, s_eces_num, s_eces_ag = [], [], []
        for X_tr_s, y_tr_s, X_te_s, y_te_s, sw_s in split_cache.values():
            pf = _make_pipeline(numeric_only=False, seed=seed).fit(X_tr_s, y_tr_s)
            pn = _make_pipeline(numeric_only=True, seed=seed).fit(X_tr_s, y_tr_s)
            pa = _make_pipeline(numeric_only=True, cols=DOMAIN_AGNOSTIC_COLS, seed=seed).fit(
                X_tr_s, y_tr_s, classifier__sample_weight=sw_s
            )
            for pipe_obj, acc_list, ece_list in (
                (pf, s_accs_full, s_eces_full),
                (pn, s_accs_num, s_eces_num),
                (pa, s_accs_ag, s_eces_ag),
            ):
                pr = pipe_obj.predict_proba(X_te_s)
                pd_ = pipe_obj.predict(X_te_s)
                acc_list.append(float(accuracy_score(y_te_s, pd_)))
                ece_list.append(_compute_calibration_metrics(y_te_s, pr, list(pipe_obj.classes_))["ece"])
        for key_name, acc_l, ece_l in (
            ("full", s_accs_full, s_eces_full),
            ("numeric_only", s_accs_num, s_eces_num),
            ("domain_agnostic_balanced", s_accs_ag, s_eces_ag),
        ):
            multi_seed_lofo[key_name]["acc"].append(round(float(np.mean(acc_l)), 4))
            multi_seed_lofo[key_name]["ece"].append(round(float(np.mean(ece_l)), 4))

    # Runtime comparison: numeric-only & domain-agnostic vs RuleBasedPolicy vs deployed full model
    num_pipe_full = _make_pipeline(numeric_only=True)
    num_pipe_full.fit(X_all_tr, y_all_tr)
    fam_counts_all = Counter(r["scenario_family"] for r in train_val)
    sw_all = np.array([1.0 / fam_counts_all[r["scenario_family"]] for r in train_val], dtype=float)
    sw_all *= len(sw_all) / sw_all.sum()
    ag_pipe_full = _make_pipeline(numeric_only=True, cols=DOMAIN_AGNOSTIC_COLS)
    ag_pipe_full.fit(X_all_tr, y_all_tr, classifier__sample_weight=sw_all)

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
            err_str = str(features.last_error or "").lower()
            row["has_error"] = int(features.last_error is not None)
            row["is_transient_error"] = int(
                any(k in err_str for k in ("429", "timeout", "transient", "rate", "tempor", "503"))
            )
            row["stagnation_ratio"] = round(
                float(features.steps_since_progress)
                / max(1.0, float(features.remaining_budget + features.steps_since_progress)),
                4,
            )
            probs = self.pipe.predict_proba(pd.DataFrame([row]))[0]
            ranked = sorted(zip(self.pipe.classes_, probs, strict=True), key=lambda p: p[1], reverse=True)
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

    runtime_policies: dict[str, RecoveryPolicy] = {
        "rule_based": RuleBasedPolicy(),
        "deployed_full": deployed,
        "safety_constrained_learned": _SafetyConstrainedLearnedPolicy(deployed),
        "numeric_only_ablation": _PipelinePolicy(num_pipe_full, "numeric_only_ablation"),
        "domain_agnostic_balanced": _PipelinePolicy(ag_pipe_full, "domain_agnostic_balanced"),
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
    macro_ag_acc = round(float(np.mean(domain_agnostic_accs)), 4) if domain_agnostic_accs else 0.0
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head_sha(),
        "command": "python -m training.evaluate_generalization",
        "artifacts_sha256": {
            "model_v1": _file_sha256(DEFAULT_MODEL_PATH),
            "train_jsonl": _file_sha256(Path("data/train.jsonl")),
            "validation_jsonl": _file_sha256(Path("data/validation.jsonl")),
            "test_jsonl": _file_sha256(Path("data/test.jsonl")),
        },
        "confidence_threshold": confidence_threshold,
        "num_families": len(per_family),
        "macro_leave_one_family_out_accuracy": macro_lofo_acc,
        "macro_lofo_numeric_only_accuracy": macro_num_only_acc,
        "macro_lofo_domain_agnostic_balanced_accuracy": macro_ag_acc,
        "calibration_summary": {
            "in_distribution_test": id_calibration,
            "lofo_mean_ece": {
                "full": round(float(np.mean(full_eces)), 4) if full_eces else 0.0,
                "numeric_only": round(float(np.mean(num_eces)), 4) if num_eces else 0.0,
                "domain_agnostic_balanced": round(float(np.mean(ag_eces)), 4) if ag_eces else 0.0,
            },
        },
        "multi_seed_test_accuracy": {
            name: {
                "seeds": eval_seeds,
                "scores": vals,
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
            for name, vals in multi_seed_val.items()
        },
        "multi_seed_lofo_summary": {
            name: {
                "seeds": eval_seeds,
                "macro_acc_scores": d["acc"],
                "macro_acc_mean": round(float(np.mean(d["acc"])), 4),
                "macro_acc_std": round(float(np.std(d["acc"])), 4),
                "mean_ece_scores": d["ece"],
                "mean_ece": round(float(np.mean(d["ece"])), 4),
                "mean_ece_std": round(float(np.std(d["ece"])), 4),
            }
            for name, d in multi_seed_lofo.items()
        },
        "ood_deployment_policy": {
            "learned_policy_default_for_ood": False,
            "recommended_ood_baseline": "rule_based",
            "rationale": "OOD LOFO accuracy remains below RuleBasedPolicy with high OOD ECE; keep learned policy opt-in and guarded by PolicyValidator + SafetyController.",
        },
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
        f"numeric_only={res['macro_lofo_numeric_only_accuracy']:.4f}, "
        f"domain_agnostic_balanced={res['macro_lofo_domain_agnostic_balanced_accuracy']:.4f}) "
        f"across {res['num_families']} families"
    )
    print("Calibration summary:", res["calibration_summary"])
    print("Multi-seed ID accuracy:", res["multi_seed_test_accuracy"])
    for fam, stats in res["per_family"].items():
        print(
            f"  {fam}: acc={stats['accuracy']:.4f}, num_only={stats['numeric_only_accuracy']:.4f}, "
            f"ag_bal={stats['domain_agnostic_balanced_accuracy']:.4f}, "
            f"ece_full={stats['full_ece']:.4f}, ece_ag={stats['domain_agnostic_ece']:.4f}"
        )
    print("Known 60 runtime:", res["runtime_comparison_known_60"])
    print("Unseen 40 runtime:", res["runtime_comparison_unseen_40"])
