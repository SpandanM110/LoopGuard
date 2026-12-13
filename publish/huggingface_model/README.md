---
language:
  - en
license: apache-2.0
library_name: scikit-learn
tags:
  - tabular-classification
  - runtime-recovery
  - ai-agents
  - langgraph
  - synthetic-data
metrics:
  - accuracy
  - precision
  - recall
  - f1
---

# LoopGuard Counterfactual Recovery Policy (`v1.2.0`)

**Source Repository:** [https://github.com/SpandanM110/LoopGuard](https://github.com/SpandanM110/LoopGuard)  
**Source Commit:** `8127398ccf9444d403d0bcbf7a3dd15af783d2ec`  
**Artifact Filename:** `loopguard_policy_v1.joblib` (`615,858` bytes)  
**Artifact SHA-256:** `ff4f729bef16c806998b2212633f8198bcea4f41b73e7a7536eee5b7fe2e9afc`  
**Kaggle Dataset:** [https://www.kaggle.com/datasets/spandanmukherjee/loopguard-counterfactual-recovery-policy](https://www.kaggle.com/datasets/spandanmukherjee/loopguard-counterfactual-recovery-policy)  
**Kaggle Reproducibility Notebook:** [https://www.kaggle.com/code/spandanmukherjee/loopguard-adaptive-runtime-recovery-experiments](https://www.kaggle.com/code/spandanmukherjee/loopguard-adaptive-runtime-recovery-experiments)  
**Hugging Face Showcase Space (Static):** [https://huggingface.co/spaces/SpandanM110/loopguard-demo](https://huggingface.co/spaces/SpandanM110/loopguard-demo)  

> **Important Scope & Safety Notice:** This artifact is a **research scikit-learn pipeline** trained on counterfactual simulator rollouts—not a Hugging Face Transformers model and not a standalone production safety controller. Cross-family Leave-One-Family-Out accuracy averages `21.42%` (`ECE = 0.6841`), Leave-Two-Families-Out scores `0/82`, and unseen-schema task completion matches rule-based execution at `50.00%`. For unseen domains, keep LoopGuard's `RuleBasedPolicy` default and enforce deterministic `SafetyController`, `PolicyValidator`, and human-approval gates.

---

## A. Model Description

LoopGuard supervises tool-using AI agents inside LangGraph runtimes to detect stalled loops, distinguish productive repetition (e.g., advancing pagination or changing poll state) from stuck execution, and select controlled recovery actions without unsafe or duplicate side effects.

This model (`model_version: 1.2.0`) predicts the next recovery action from task context and trajectory progress features extracted via [`build_feature_row`](https://github.com/SpandanM110/LoopGuard/blob/main/loopguard/policy/model_policy.py).

### Learned Classes vs. Runtime Action Space

While LoopGuard's runtime supports **six** recovery actions (`CONTINUE`, `RETRY_MODIFIED`, `SWITCH_TOOL`, `REPLAN`, `ASK_HUMAN`, `STOP`), this trained artifact outputs **five learned classes**:

1. `ASK_HUMAN`
2. `CONTINUE`
3. `REPLAN`
4. `RETRY_MODIFIED`
5. `SWITCH_TOOL`

**`STOP` is not a learned class of this checkpoint.** It remains a controller/validator-level safety action triggered deterministically at the runtime boundary (e.g., budget exhaustion, low confidence `< 0.55`, or unrecoverable failure).

---

## B. Intended Use

**Appropriate for:**
- Research on adaptive agent runtime recovery and counterfactual action selection.
- Offline classification evaluation and ablation experiments against rule-based and rule-imitation baselines.
- Controlled LangGraph simulation experiments wrapped by deterministic `SafetyController` and `PolicyValidator` guards.

**Not suitable as:**
- A standalone safety controller or unrestricted production execution policy.
- A replacement for human-in-the-loop approval on destructive tool calls.
- A universally generalizable out-of-distribution recovery policy across unseen tool schemas.

---

## C. Architecture

Standard `scikit-learn` `Pipeline` (`1.10.0`, serialized with `joblib==1.6.0`), not compatible with `transformers`:

```text
Input row: text + 13 numeric trajectory/progress features
  ├── "text" ("<task> | error=<last_error or 'none'> | risk=<last_risk_level>")
  │     └── TfidfVectorizer(max_features=128, ngram_range=(1, 2))
  ├── Numeric ProgressFeatures (13 columns)
  │     └── StandardScaler()
  └── ColumnTransformer (sparse_threshold=0.0)
        └── HistGradientBoostingClassifier(
              max_iter=150, max_depth=6, learning_rate=0.08, random_state=42
            )
              └── 5-class recovery action probabilities
```

`build_feature_row()` intentionally excludes `scenario_family` and `split_group` to prevent leakage.

---

## D. Training Data & Split Hygiene

Trained on counterfactual simulator rollouts generated with `python -m training.generate_dataset` across 12 synthetic scenario families, evaluating all 6 candidate actions per prefix (`RuleBasedPolicy` default follow-up controller; `86.67%` unanimous agreement across 4 follow-up strategies on 60 tested prefixes):

| Split | Seed Range | Examples | SHA-256 |
|---|---|---:|---|
| Train (`data/train.jsonl`) | `seed_000`–`seed_049` | 1,698 | `faefcec11755c370bc73910e29e2563113edee3d36c32e7636c4ced6d8f54bd6` |
| Validation (`data/validation.jsonl`) | `seed_050`–`seed_059` | 342 | `3304526c5b715dc815e5bc264ea856b97c418fbb1ba0a3d80b81372d72f0a7fa` |
| Held-out Test (`data/test.jsonl`) | `seed_060`–`seed_074` | 509 | `1bbda6b7eb1dab7d6d13346a0cdb297f7f5ef588f7d5ad6cce0ef0b8a77df2e7` |

- Verified **zero `split_group` overlap** across train/validation/test, **zero `train`/`test` task-text overlap**, and **zero overlap** with benchmark seeds `100`–`139` (`benchmarks/results/dataset_audit.json`).
- A separate rule-imitation baseline (`data/rule_imitation_*.jsonl`) exists for comparison and is kept strictly separate.

---

## E. Evaluation

### 1. Held-Out Classification Evaluation (`data/test.jsonl`, 509 examples)

Evaluated on the untouched 509-example counterfactual held-out split (`evaluation/held_out_results.json`):

| Policy | Accuracy on Counterfactual Test Split (`n=509`) |
|---|---:|
| `RuleBasedPolicy` | 47.15% (`0.4715`) |
| `loopguard_rule_imitation_v1.joblib` | 47.15% (`0.4715`) |
| **Counterfactual Outcome-Supervised (`loopguard_policy_v1.joblib`)** | **100.00% (`1.0000`)** |

Per-class held-out test metrics (`support=509`):
- `ASK_HUMAN`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support=15`)
- `CONTINUE`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support=202`)
- `REPLAN`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support=15`)
- `RETRY_MODIFIED`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support=255`)
- `SWITCH_TOOL`: Precision `1.00`, Recall `1.00`, F1 `1.00` (`support=22`)

*(Note: `model_metadata.json` also records `validation_accuracy: 1.0` on the 342 validation examples from training time; both splits share simulator structure within the 12 scenario families.)*

### 2. Synthetic Runtime Benchmark (`p2_480_benchmark.json`, generating commit `8226317`)

Across **480 synthetic LangGraph tasks** (`12` families × `40` seeds `100`–`139`, bounded 2-step attribution `(step, step + 2]`):

| Configuration | Completion (TCR) | 95% Wilson CI | Recovery Success (RSR) | Wasted Calls | FIR |
|---|---:|---|---:|---:|---:|
| Unprotected | 41.67% (200/480) | `[37.34%, 46.13%]` | 0.00% | 2,580 | 0.00% |
| Rule-Based | 83.33% (400/480) | `[79.74%, 86.40%]` | 80.95% | 860 | 12.50% |
| Rule-Imitation | 83.33% (400/480) | `[79.74%, 86.40%]` | 45.95% | 1,220 | 12.50% |
| **Counterfactual Outcome-Supervised** | **100.00% (480/480)** | **`[99.21%, 100.00%]`** | **100.00%** | **420** | **0.00%** |

### 3. Generalization & OOD Evaluation (`evaluation/generalization_summary.json`)

- **Unseen Tool & Schema Suite (`40` tasks):** Outcome-supervised achieves **50.00%** TCR (`[35.20%, 64.80%]` Wilson CI, `170` wasted calls, `0` FIR), matching `RuleBasedPolicy` (`50.00%`, `100` wasted) while outperforming rule-imitation (`25.00%`, `200` wasted).
- **Leave-One-Family-Out (12 splits × 3 seeds):** Full model averages **21.42%** macro LOFO accuracy with out-of-distribution **ECE = 0.6841** (`numeric_only`: `39.68%` LOFO, `ECE = 0.5952`; `domain_agnostic_balanced`: `37.50%` LOFO, `ECE = 0.6107`).
- **Leave-Two-Families-Out (`delayed_recovery_retry`, `polling_changing_state`, `82` test examples):** **0.00% (`0/82`)** cross-family accuracy.

---

## F. Limitations

1. Synthetic simulator scenarios do not represent real-world enterprise tool failures or LLM latency patterns.
2. Cross-family OOD transfer is weak (`21.42%` macro LOFO; `0/82` L2FO) because TF-IDF text features overfit family phrasing and held-out classes may be rare in remaining families.
3. Unseen tool-schema completion (`50%`) does not surpass rule-based recovery overall (`170` vs `100` wasted calls).
4. Predicted probabilities are overconfident under distribution shift (`OOD ECE = 0.6841`).
5. Policy accuracy depends on domain-accurate `ProgressEvaluator` / `ProgressFeatures` extraction.
6. Deterministic `SafetyController`, `PolicyValidator`, authorization allowlists, and human approval gates remain mandatory.
7. Never permit this research classifier to authorize destructive tool operations autonomously.
8. Validate and calibrate on domain-specific held-out trajectories before any controlled production trial.

---

## G. Security Considerations

- **Untrusted `joblib` deserialization risk:** `joblib` uses pickle under the hood and can execute arbitrary code when loading untrusted files. Always verify the SHA-256 checksum (`ff4f729bef16c806998b2212633f8198bcea4f41b73e7a7536eee5b7fe2e9afc`) against `model_metadata.json` and download only from trusted sources.
- Keep `SafetyController` and `PolicyValidator` active at runtime so low-confidence, malformed, or disallowed actions fall back safely and destructive calls require authenticated human approval (`ASK_HUMAN`).
- Sanitize trajectory logs and observations before recording datasets or calling hosted LLM endpoints.

---

## H. Quickstart & Verification

Tested in **Python 3.12** with pinned `requirements.txt` (`joblib==1.6.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pydantic==2.14.4`, `scikit-learn==1.10.0`):

```bash
pip install -r requirements.txt
python examples/inspect_model.py
python examples/predict_recovery_action.py
```

Canonical feature construction (`build_feature_row` + `ProgressFeatures`) lives in the GitHub repository at [`loopguard/policy/model_policy.py`](https://github.com/SpandanM110/LoopGuard/blob/main/loopguard/policy/model_policy.py) and [`loopguard/schemas.py`](https://github.com/SpandanM110/LoopGuard/blob/main/loopguard/schemas.py):

```python
import hashlib, json, joblib, pandas as pd
from loopguard.policy.model_policy import build_feature_row
from loopguard.schemas import ProgressFeatures

with open("model_metadata.json", encoding="utf-8") as f:
    meta = json.load(f)
with open("loopguard_policy_v1.joblib", "rb") as f:
    assert hashlib.sha256(f.read()).hexdigest() == meta["artifact_sha256"]

pipeline = joblib.load("loopguard_policy_v1.joblib")
feats = ProgressFeatures(
    repeated_action_count=0,
    identical_argument_ratio=1.0,
    identical_observation_ratio=1.0,
    unique_observation_count=1,
    progress_trend=20.0,
    consecutive_errors=0,
    steps_since_progress=0,
    remaining_budget=9,
    tool_switch_count=0,
    intervention_count=0,
    task_completion_signal=False,
    last_error=None,
    last_risk_level="low",
    same_tool_different_args_count=0,
)
row = build_feature_row("Retrieve all active customer records (batch 60)", feats)
print("Recovery action:", pipeline.predict(pd.DataFrame([row]))[0])
```

### Citation & Canonical References

- GitHub Repository: https://github.com/SpandanM110/LoopGuard
- Kaggle Dataset: https://www.kaggle.com/datasets/spandanmukherjee/loopguard-counterfactual-recovery-policy
- Kaggle Reproducibility Notebook: https://www.kaggle.com/code/spandanmukherjee/loopguard-adaptive-runtime-recovery-experiments
- Hugging Face Model: https://huggingface.co/SpandanM110/loopguard-recovery-policy
- Dataset Methodology (`DATASET.md`): https://github.com/SpandanM110/LoopGuard/blob/main/DATASET.md
- Benchmark Report (`BENCHMARK.md`): https://github.com/SpandanM110/LoopGuard/blob/main/BENCHMARK.md
- Generalization Experiments (`EXPERIMENTS.md`): https://github.com/SpandanM110/LoopGuard/blob/main/EXPERIMENTS.md
- Known Limitations (`LIMITATIONS.md`): https://github.com/SpandanM110/LoopGuard/blob/main/LIMITATIONS.md
- Architecture (`ARCHITECTURE.md`): https://github.com/SpandanM110/LoopGuard/blob/main/ARCHITECTURE.md
