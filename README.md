# `sci-evals` — 12-Step Scientific Experimental Evaluation Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Install with uv](https://img.shields.io/badge/install-uv_%7C_uvx-5c2d91.svg)](#install-with-uv)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **A standalone scientific evaluation library and CLI built from theoretical-chemistry and data-science experimental discipline.**

`sci-evals` enforces a defensible 12-step evaluation workflow for systems built on language models (and includes a Step 0.5 **Eval Rigor Triage** check to decide when a project requires full 12-step experimental evals versus standard deterministic engineering tests).

---

## Install with `uv`

```bash
# Option A: Clone and sync locally (reproducible via uv.lock)
git clone https://github.com/gafergus/sci-evals.git
cd sci-evals
uv sync
uv run pytest -v
uv run python examples/explanatory_walkthrough.py

# Option B: Install globally as a CLI tool
uv tool install git+https://github.com/gafergus/sci-evals.git

# Option C: Add to another uv-managed project (e.g., sci-agent)
uv add git+https://github.com/gafergus/sci-evals.git
```

---

## The 12-Step Experimental Process

| Step | API / Command | What It Enforces |
| :--- | :--- | :--- |
| **0.5** | `triage_eval_mode(...)` / `sci-evals triage` | Decides `experimental_12_step` vs. `standard_engineering` before building. |
| **1** | `register_targets(...)` / `amend_targets(...)` | Pre-registers costly error, targets with reasons, launch rule, and minimum sample size (with Rule-of-3 95% upper error bound). Blocks edits after hold-out scoring. |
| **2** | `split_and_seal_holdout(...)` | Time-ordered split into working set + read-only passphrase-sealed hold-out; checks mix for "do nothing" controls. |
| **3** | `audit_label_provenance(...)` | Tracks `human` vs. `model_draft_unchecked` provenance, marks scores `PROVISIONAL` when mostly unchecked, and samples agreements for human audit. |
| **4–5** | `score_and_compare_baseline(...)` | Deterministic outcome grading (partial + strict counts), baseline + fallback scoring, and exact two-sided paired McNemar's test. |
| **6** | `log_experiment(...)` / `run_zero_model_replay(...)` | Logs one change at a time with raw answers and versions; replays archived model answers through updated code with zero LLM calls. |
| **7** | `record_failure_ruling(...)` | Records human rulings (`model_wrong`, `code_wrong`, `label_wrong`, `unclear`) and auto-pins confirmed failures into the regression suite. |
| **8–9** | `run_attack_and_ablation(...)` | Runs attacks + clean controls (model alone vs. whole system) and fooled-model safeguard ablation. |
| **10** | `measure_repeat_variance(...)` | Measures frozen repeat-trial consistency (`pass@k` and `pass^k`). |
| **11** | `judge_holdout_blind(...)` | One-shot blind hold-out judging requiring explicit yes/no booleans and optional second-judge inter-rater agreement. |
| **12** | `decide_launch(...)` | Applies the pre-registered `LAUNCH / PILOT / DONT_LAUNCH` rule with cautions and verifies the SHA-256 tamper-evident eval trail. |

---

## License

MIT License. Copyright (c) 2026 Glen Ferguson.
