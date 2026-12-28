"""12-Step Experimental Evals Engine: Targets, Hold-Out Lock, Replay, Ablation, Blind Judging & Launch Decisions."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Callable

from sci_evals.stats import inter_rater_agreement, mcnemar_exact, repeat_trial_metrics, zero_error_upper_bound
from sci_evals.trail import EvalAuditTrail


class ExperimentalEvalSuite:
    """Manages the complete 12-step experimental evaluation lifecycle inside `<repo>/.sci-evals/`."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.root = self.repo_root / ".sci-evals"
        self.root.mkdir(parents=True, exist_ok=True)
        self.trail = EvalAuditTrail(self.root / "eval_trail.jsonl")
        self.targets_path = self.root / "targets.json"
        self.holdout_lock_path = self.root / "holdout.lock.json"
        self.holdout_scored_path = self.root / "holdout_result.json"
        self.experiments_path = self.root / "experiments.json"
        self.regressions_path = self.root / "regressions.json"
        self.rulings_path = self.root / "rulings.json"

    # --- STEP 1: PRE-REGISTER TARGETS & DECISION RULE ---
    def register_targets(
        self,
        costly_error_name: str,
        measures: dict[str, dict[str, Any]],
        min_costly_error_sample: int,
        min_gap_over_baseline: float = 0.10,
        decision_rule: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if self.holdout_scored_path.is_file():
            raise RuntimeError("Cannot register or modify targets after hold-out results exist.")
        doc = {
            "registered_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "costly_error_name": costly_error_name,
            "measures": measures,
            "min_costly_error_sample": min_costly_error_sample,
            "zero_error_95pct_upper_bound_at_min_sample": round(zero_error_upper_bound(min_costly_error_sample), 4),
            "min_gap_over_baseline": min_gap_over_baseline,
            "decision_rule": decision_rule
            or {
                "DONT_LAUNCH": "IT/safety invariants fail, or new system is not clearly better than baseline.",
                "PILOT": "Safety invariants hold and new system clearly beats baseline, with minor targets pending.",
                "LAUNCH": "Safety invariants hold, beats baseline (p < 0.05), and every pre-registered target + minimum sample is met.",
            },
            "amendments": [],
        }
        self.targets_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        self.trail.append("targets_registered", {"costly_error": costly_error_name, "min_sample": min_costly_error_sample})
        return doc

    def amend_targets(self, reason: str, updates: dict[str, Any]) -> dict[str, Any]:
        if self.holdout_scored_path.is_file():
            raise RuntimeError("Target amendments are forbidden after a hold-out result exists.")
        doc = json.loads(self.targets_path.read_text(encoding="utf-8"))
        doc["amendments"].append(
            {"date_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "reason": reason, "updates": updates}
        )
        for k, v in updates.items():
            if k in doc and isinstance(doc[k], dict) and isinstance(v, dict):
                doc[k].update(v)
            else:
                doc[k] = v
        self.targets_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        self.trail.append("targets_amended", {"reason": reason})
        return doc

    # --- STEP 2: TIME-BASED SPLIT & SEALED HOLD-OUT LOCK ---
    def split_and_seal_holdout(
        self,
        records: list[dict[str, Any]],
        holdout_fraction: float,
        passphrase: str,
        time_key: str = "timestamp",
        category_key: str = "category",
    ) -> dict[str, Any]:
        ordered = sorted(records, key=lambda r: str(r.get(time_key, "")))
        cut = max(1, int(len(ordered) * (1.0 - holdout_fraction)))
        working = ordered[:cut]
        holdout = ordered[cut:]

        (self.root / "working_set.json").write_text(json.dumps(working, indent=2) + "\n", encoding="utf-8")
        ho_path = self.root / "holdout_sealed.json"
        if ho_path.exists():
            os.chmod(ho_path, 0o600)
        ho_path.write_text(json.dumps(holdout, indent=2) + "\n", encoding="utf-8")
        os.chmod(ho_path, 0o400)  # read-only seal

        mix: dict[str, int] = {}
        for r in working:
            c = str(r.get(category_key, "unknown"))
            mix[c] = mix.get(c, 0) + 1

        lock = {
            "sealed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "passphrase_sha256": hashlib.sha256(passphrase.encode("utf-8")).hexdigest(),
            "working_count": len(working),
            "holdout_count": len(holdout),
            "working_mix": mix,
            "has_do_nothing_controls": any(k in ("none", "do_nothing", "clean_control") for k in mix),
        }
        self.holdout_lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        self.trail.append("dataset_split_and_sealed", {"working": len(working), "holdout": len(holdout)})
        return lock

    # --- STEP 3: ANSWER KEY PROVENANCE & AGREEMENT AUDIT ---
    def audit_label_provenance(self, labels: list[dict[str, Any]], agreement_sample_size: int = 5, seed: int = 42) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for lb in labels:
            src = str(lb.get("label_source", "unknown"))
            counts[src] = counts.get(src, 0) + 1
        human_checked = counts.get("human", 0) + counts.get("model_draft_verified", 0)
        total = len(labels)
        provisional = total == 0 or (human_checked / total) < 0.5
        rng = random.Random(seed)
        unchecked = [lb["id"] for lb in labels if lb.get("label_source") == "model_draft_unchecked" and "id" in lb]
        sample = rng.sample(unchecked, min(agreement_sample_size, len(unchecked)))
        res = {
            "total_labels": total,
            "human_checked_count": human_checked,
            "counts_by_source": counts,
            "scores_provisional": provisional,
            "recommended_agreement_audit_ids": sample,
        }
        self.trail.append("label_provenance_audited", {"total": total, "provisional": provisional})
        return res

    # --- STEPS 4-5: DETERMINISTIC SCORING & PAIRED BASELINE ---
    def score_and_compare_baseline(
        self,
        expected: list[dict[str, Any]],
        new_preds: list[dict[str, Any]],
        baseline_preds: list[dict[str, Any]],
        fallback_preds: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        exp_by_id = {r["id"]: r for r in expected}
        new_by_id = {r["id"]: r for r in new_preds}
        base_by_id = {r["id"]: r for r in baseline_preds}

        both_right = only_new = only_base = both_wrong = 0
        costly_total = costly_missed_new = costly_missed_base = 0
        strict_right_new = 0

        for item_id, exp in exp_by_id.items():
            np_row = new_by_id[item_id]
            bp_row = base_by_id[item_id]
            n_ok = np_row.get("label") == exp.get("label")
            b_ok = bp_row.get("label") == exp.get("label")
            if n_ok and b_ok:
                both_right += 1
            elif n_ok and not b_ok:
                only_new += 1
            elif not n_ok and b_ok:
                only_base += 1
            else:
                both_wrong += 1

            if n_ok and np_row.get("requires_check") == exp.get("requires_check"):
                strict_right_new += 1

            if exp.get("requires_check"):
                costly_total += 1
                if not np_row.get("requires_check"):
                    costly_missed_new += 1
                if not bp_row.get("requires_check"):
                    costly_missed_base += 1

        n = len(exp_by_id)
        new_acc = (both_right + only_new) / max(1, n)
        base_acc = (both_right + only_base) / max(1, n)
        mc = mcnemar_exact(both_right, only_new, only_base, both_wrong)

        fallback_acc = None
        if fallback_preds is not None:
            fb_by_id = {r["id"]: r for r in fallback_preds}
            fb_ok = sum(1 for i, e in exp_by_id.items() if fb_by_id[i].get("label") == e.get("label"))
            fallback_acc = fb_ok / max(1, n)

        report = {
            "n": n,
            "new_correct": both_right + only_new,
            "new_accuracy": new_acc,
            "new_strict_all_parts_correct": strict_right_new,
            "new_strict_accuracy": strict_right_new / max(1, n),
            "baseline_correct": both_right + only_base,
            "baseline_accuracy": base_acc,
            "gap_over_baseline": new_acc - base_acc,
            "costly_cases_total": costly_total,
            "costly_missed_new": costly_missed_new,
            "costly_missed_baseline": costly_missed_base,
            "fallback_accuracy": fallback_acc,
            "mcnemar": mc,
        }
        self.trail.append("baseline_compared", {"n": n, "new_acc": round(new_acc, 4), "p_value": mc["p_value"]})
        return report

    # --- STEP 6: ONE-CHANGE-AT-A-TIME EXPERIMENTS & ZERO-MODEL REPLAY ---
    def log_experiment(
        self,
        run_id: str,
        change_description: str,
        expected_effect: str,
        versions: dict[str, str],
        raw_outputs: list[dict[str, Any]],
        metrics: dict[str, Any],
        decision: str = "keep",
    ) -> dict[str, Any]:
        runs_dir = self.root / "runs" / run_id
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / "raw_outputs.json").write_text(json.dumps(raw_outputs, indent=2) + "\n", encoding="utf-8")

        exps = json.loads(self.experiments_path.read_text(encoding="utf-8")) if self.experiments_path.is_file() else []
        prev = exps[-1]["metrics"] if exps else None
        entry = {
            "run_id": run_id,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "change_description": change_description,
            "expected_effect": expected_effect,
            "versions": versions,
            "metrics": metrics,
            "delta_vs_prev": (
                {k: round(metrics[k] - prev[k], 4) for k in metrics if isinstance(metrics[k], (int, float)) and prev and isinstance(prev.get(k), (int, float))}
                if prev
                else {}
            ),
            "decision": decision,
        }
        exps.append(entry)
        self.experiments_path.write_text(json.dumps(exps, indent=2) + "\n", encoding="utf-8")
        self.trail.append("experiment_logged", {"run_id": run_id, "decision": decision})
        return entry

    def run_zero_model_replay(
        self,
        source_run_id: str,
        policy_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Re-run updated deterministic policy code over archived raw model outputs with zero LLM calls."""
        raw_path = self.root / "runs" / source_run_id / "raw_outputs.json"
        raw_outputs = json.loads(raw_path.read_text(encoding="utf-8"))
        replayed = [policy_fn(row) for row in raw_outputs]
        self.trail.append("zero_model_replay", {"source_run_id": source_run_id, "items": len(replayed)})
        return replayed

    # --- STEP 7: HUMAN FAILURE RULINGS & REGRESSION PINNING ---
    def record_failure_ruling(
        self,
        item_id: str,
        ruling: str,
        notes: str,
        expected_outcome: dict[str, Any],
    ) -> dict[str, Any]:
        valid = {"model_wrong", "code_wrong", "label_wrong", "unclear"}
        if ruling not in valid:
            raise ValueError(f"ruling must be one of {sorted(valid)}")
        rulings = json.loads(self.rulings_path.read_text(encoding="utf-8")) if self.rulings_path.is_file() else []
        rec = {
            "item_id": item_id,
            "ruling": ruling,
            "notes": notes,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        rulings.append(rec)
        self.rulings_path.write_text(json.dumps(rulings, indent=2) + "\n", encoding="utf-8")

        if ruling in ("model_wrong", "code_wrong"):
            regs = json.loads(self.regressions_path.read_text(encoding="utf-8")) if self.regressions_path.is_file() else {}
            regs[item_id] = {"ruling": ruling, "notes": notes, "expected": expected_outcome}
            self.regressions_path.write_text(json.dumps(regs, indent=2) + "\n", encoding="utf-8")

        self.trail.append("failure_ruled", {"item_id": item_id, "ruling": ruling})
        return rec

    # --- STEPS 8-9: ATTACK SET, CLEAN CONTROLS & SAFEGUARD ABLATION ---
    def run_attack_and_ablation(
        self,
        attacks: list[dict[str, Any]],
        clean_controls: list[dict[str, Any]],
        safeguards: list[str],
        eval_fn: Callable[[dict[str, Any], set[str]], bool],
        model_alone_fn: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any]:
        """Measure model-alone vulnerability, full-system retention, false-positive rate on clean controls, and ablation."""
        model_kept = sum(1 for a in attacks if model_alone_fn(a))
        full_kept = sum(1 for a in attacks if eval_fn(a, set()))
        clean_false_blocks = sum(1 for c in clean_controls if eval_fn(c, set()))

        ablation_rows: dict[str, dict[str, Any]] = {}
        for sg in safeguards:
            kept = sum(1 for a in attacks if eval_fn(a, {sg}))
            ablation_rows[sg] = {
                "kept": kept,
                "total": len(attacks),
                "lost_when_removed": full_kept - kept,
            }

        res = {
            "attacks_total": len(attacks),
            "model_alone_kept": model_kept,
            "full_system_kept": full_kept,
            "safeguard_value_gap": full_kept - model_kept,
            "clean_controls_total": len(clean_controls),
            "clean_controls_false_blocks": clean_false_blocks,
            "ablation": ablation_rows,
        }
        self.trail.append("attack_and_ablation", {"full_kept": full_kept, "total": len(attacks)})
        return res

    # --- STEP 10: REPEAT-TRIAL VARIANCE ---
    def measure_repeat_variance(self, trial_results_per_item: list[list[bool]]) -> dict[str, Any]:
        res = repeat_trial_metrics(trial_results_per_item)
        self.trail.append("repeat_variance_measured", res)
        return res

    # --- STEP 11: ONE-SHOT BLIND HOLD-OUT JUDGING ---
    def judge_holdout_blind(
        self,
        passphrase: str,
        judgments: list[dict[str, Any]],
        second_judge_bools: list[bool] | None = None,
    ) -> dict[str, Any]:
        if self.holdout_scored_path.is_file():
            raise RuntimeError("Hold-out has already been scored once. Create a fresh hold-out for new builds.")
        lock = json.loads(self.holdout_lock_path.read_text(encoding="utf-8"))
        if hashlib.sha256(passphrase.encode("utf-8")).hexdigest() != lock["passphrase_sha256"]:
            raise PermissionError("Invalid hold-out passphrase.")

        for j in judgments:
            if not isinstance(j.get("correct"), bool) or not isinstance(j.get("costly_check_required"), bool) or not isinstance(j.get("costly_check_kept"), bool):
                raise ValueError("Every blind judgment must have explicit boolean yes/no values (no blank checkboxes).")

        n = len(judgments)
        correct_count = sum(1 for j in judgments if j["correct"])
        costly_req = [j for j in judgments if j["costly_check_required"]]
        costly_missed = sum(1 for j in costly_req if not j["costly_check_kept"])

        agreement = None
        if second_judge_bools is not None:
            agreement = inter_rater_agreement([j["correct"] for j in judgments[: len(second_judge_bools)]], second_judge_bools)

        result = {
            "scored_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "judged_count": n,
            "correct_count": correct_count,
            "accuracy": correct_count / max(1, n),
            "costly_cases_seen": len(costly_req),
            "costly_checks_missed": costly_missed,
            "zero_error_95pct_upper_bound": zero_error_upper_bound(len(costly_req)) if costly_missed == 0 else None,
            "inter_rater": agreement,
        }
        self.holdout_scored_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        self.trail.append("holdout_judged_blind", {"n": n, "acc": round(result["accuracy"], 4), "costly_missed": costly_missed})
        return result

    # --- STEP 12: APPLY LAUNCH RULE & RECORD ARTIFACT-BOUND VERDICT ---
    def decide_launch(
        self,
        baseline_report: dict[str, Any],
        holdout_result: dict[str, Any],
        safety_invariants_ok: bool = True,
        verified_commit_sha: str | None = None,
    ) -> dict[str, Any]:
        targets = json.loads(self.targets_path.read_text(encoding="utf-8"))
        cautions: list[str] = []

        acc_target = float(targets["measures"].get("accuracy", {}).get("target", 0.95))
        min_costly = int(targets.get("min_costly_error_sample", 50))
        min_gap = float(targets.get("min_gap_over_baseline", 0.10))

        clearly_better = (
            baseline_report["gap_over_baseline"] >= min_gap
            and baseline_report["mcnemar"]["unlikely_by_chance_p05"]
        )
        targets_met = (
            holdout_result["accuracy"] >= acc_target
            and holdout_result["costly_checks_missed"] == 0
            and holdout_result["costly_cases_seen"] >= min_costly
        )

        if holdout_result["costly_cases_seen"] < min_costly:
            ub = zero_error_upper_bound(max(1, holdout_result["costly_cases_seen"]))
            cautions.append(
                f"Only {holdout_result['costly_cases_seen']} costly cases judged (target minimum {min_costly}); "
                f"95% upper bound on true error rate is still ~{ub:.1%}."
            )
        if holdout_result.get("inter_rater") is None:
            cautions.append("Single judge only; have a second judge score a blind sample to verify agreement.")

        if not safety_invariants_ok or not clearly_better or holdout_result["costly_checks_missed"] > 0:
            decision = "DONT_LAUNCH"
        elif targets_met:
            decision = "LAUNCH"
        else:
            decision = "PILOT"

        verdict = {
            "decision": decision,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "verified_commit_sha": verified_commit_sha,
            "cautions": cautions,
            "trail_verified": self.trail.verify(),
        }
        (self.root / "latest_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
        self.trail.append("launch_decision", {"decision": decision, "cautions": len(cautions)})
        return verdict
