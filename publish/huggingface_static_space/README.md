---
title: LoopGuard Runtime Recovery Demo
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: LoopGuard 3-policy showcase, HITL demo & benchmarks.
---

# LoopGuard — Interactive Runtime Recovery Showcase (`sdk: static`)

Static interactive showcase for **[LoopGuard](https://github.com/SpandanM110/LoopGuard): Adaptive Runtime Recovery for AI Agents**, built from verified precomputed execution traces generated via `LoopGuardLangGraphRunner`, `RuleBasedPolicy`, and `models/loopguard_policy_v1.joblib` (`v1.2.0`).

> **Static Space Disclosure:** Hugging Face free-tier Spaces support static client-side apps (`sdk: static`). All traces shown here are genuine outputs recorded from local LoopGuard LangGraph execution (`seed=100` across `Demos A–D` and all `12` families + durable HITL/kill-switch runs). To run the live Python Streamlit server (`app/dashboard.py`) with arbitrary seeds and SQLite persistence, clone the repository and run `streamlit run app/dashboard.py` (or deploy on Streamlit Community Cloud / HF PRO Docker).

### Related Published Artifacts
- **GitHub Repository:** [SpandanM110/LoopGuard](https://github.com/SpandanM110/LoopGuard)
- **Hugging Face Model (`v1.2.0`):** [SpandanM110/loopguard-recovery-policy](https://huggingface.co/SpandanM110/loopguard-recovery-policy)
- **Kaggle Dataset:** [spandanmukherjee/loopguard-counterfactual-recovery-policy](https://www.kaggle.com/datasets/spandanmukherjee/loopguard-counterfactual-recovery-policy)
- **Kaggle Reproducibility Notebook:** [LoopGuard Adaptive Runtime Recovery Experiments](https://www.kaggle.com/code/spandanmukherjee/loopguard-adaptive-runtime-recovery-experiments)
