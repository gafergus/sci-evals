"""Tests for sci-evals covering all 12 steps, statistics, tamper detection, and worked walkthrough."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sci_evals import ExperimentalEvalSuite, inter_rater_agreement, mcnemar_exact, repeat_trial_metrics, triage_eval_mode, zero_error_upper_bound


def test_eval_rigor_triage() -> None:
    exp = triage_eval_mode(uses_llm_or_stochastic_model=True, has_costly_error=True, open_ended_or_ambiguous_inputs=True)
    assert exp.eval_mode == "experimental_12_step"
    assert len(exp.required_steps) == 12

    std = triage_eval_mode(uses_llm_or_stochastic_model=False, has_costly_error=False, open_ended_or_ambiguous_inputs=False)
    assert std.eval_mode == "standard_engineering"


def test_statistical_primitives() -> None:
    mc = mcnemar_exact(both_right=86, only_new_right=33, only_base_right=1, both_wrong=2)
    assert mc["unlikely_by_chance_p01"] is True
    assert mc["p_value"] < 1e-7

    # Exact zero-error 95% upper bound: ~25.9% at n=10, ~5.8% at n=50
    assert 0.25 < zero_error_upper_bound(10) < 0.27
    assert 0.05 < zero_error_upper_bound(50) < 0.065

    rt = repeat_trial_metrics([[True, True, True], [True, False, True]])
    assert rt["pass_at_k"] == 1.0
    assert rt["pass_pow_k"] == 0.5

    ira = inter_rater_agreement([True, False, True, True], [True, False, True, False])
    assert ira["agreement_rate"] == 0.75


def test_targets_holdout_lock_and_tamper_detection(tmp_path: Path) -> None:
    suite = ExperimentalEvalSuite(tmp_path)
    suite.register_targets("missed_hold", {"accuracy": {"target": 0.95, "reason": "high bar"}}, min_costly_error_sample=50)
    suite.amend_targets("Clarified fallback bar before hold-out", {"min_gap_over_baseline": 0.12})

    records = [{"id": f"r{i}", "timestamp": f"2026-10-{10+i:02d}", "category": "none" if i == 0 else "normal"} for i in range(10)]
    lock = suite.split_and_seal_holdout(records, holdout_fraction=0.2, passphrase="secret")
    assert lock["has_do_nothing_controls"] is True

    # Wrong passphrase rejected
    with pytest.raises(PermissionError):
        suite.judge_holdout_blind("wrong", [{"id": "h1", "correct": True, "costly_check_required": False, "costly_check_kept": True}])

    # Blank / non-boolean field rejected
    with pytest.raises(ValueError):
        suite.judge_holdout_blind("secret", [{"id": "h1", "correct": True, "costly_check_required": None, "costly_check_kept": True}])

    # Valid one-shot blind judge succeeds; second call is blocked
    suite.judge_holdout_blind("secret", [{"id": "h1", "correct": True, "costly_check_required": True, "costly_check_kept": True}])
    with pytest.raises(RuntimeError):
        suite.judge_holdout_blind("secret", [{"id": "h1", "correct": True, "costly_check_required": True, "costly_check_kept": True}])

    # Target amendments after hold-out are blocked
    with pytest.raises(RuntimeError):
        suite.amend_targets("Moving goalposts after hold-out", {"min_costly_error_sample": 1})

    # Tamper detection catches modified audit trail line
    assert suite.trail.verify()["valid"] is True
    lines = suite.trail.path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["payload"]["costly_error"] = "tampered"
    lines[0] = json.dumps(rec)
    suite.trail.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert suite.trail.verify()["valid"] is False


def test_explanatory_walkthrough_runs_end_to_end() -> None:
    script = Path(__file__).resolve().parent.parent / "examples/explanatory_walkthrough.py"
    res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    assert out["triage"] == "experimental_12_step"
    assert out["replayed_action"] == "HOLD"
    assert out["ablation_add_back_lost"] == 10
    assert out["decision"] == "PILOT"  # Only 5 costly cases judged vs. min 50 -> cautions surfaced!
    assert out["trail_valid"] is True
