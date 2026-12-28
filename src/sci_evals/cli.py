"""CLI Entrypoint for `sci-evals`."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from sci_evals.engine import ExperimentalEvalSuite
from sci_evals.stats import mcnemar_exact, zero_error_upper_bound
from sci_evals.trail import EvalAuditTrail
from sci_evals.triage import triage_eval_mode


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sci-evals",
        description="12-Step Scientific Experimental Evaluation Engine.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("triage", help="Step 0.5: Decide experimental 12-step evals vs. standard engineering evals.")
    p_tr.add_argument("--llm", action="store_true", help="System uses an LLM or stochastic model.")
    p_tr.add_argument("--costly-error", action="store_true", help="System has a named costly error.")
    p_tr.add_argument("--ambiguous", action="store_true", help="Inputs are open-ended or ambiguous.")
    p_tr.add_argument("--multi-step", action="store_true", help="Agent takes multi-step tool actions.")

    p_r3 = sub.add_parser("sample-bound", help="Compute exact 95%% upper error bound when 0 errors occur in n cases.")
    p_r3.add_argument("--n", type=int, required=True)

    p_mc = sub.add_parser("mcnemar", help="Run exact two-sided paired McNemar test.")
    p_mc.add_argument("--both-right", type=int, default=0)
    p_mc.add_argument("--only-new", type=int, required=True)
    p_mc.add_argument("--only-base", type=int, required=True)
    p_mc.add_argument("--both-wrong", type=int, default=0)

    p_ver = sub.add_parser("verify-trail", help="Verify SHA-256 tamper-evident eval trail integrity.")
    p_ver.add_argument("--repo", type=Path, default=Path("."))

    sub.add_parser("demo", help="Run the explanatory 12-step Billing & Fraud-Hold walkthrough in a temp directory.")

    args = parser.parse_args()
    if args.cmd == "triage":
        print(json.dumps(triage_eval_mode(args.llm, args.costly_error, args.ambiguous, args.multi_step).to_dict(), indent=2))
    elif args.cmd == "sample-bound":
        ub = zero_error_upper_bound(args.n)
        print(json.dumps({"n_zero_error_cases": args.n, "upper_error_bound_95pct": round(ub, 4), "percent": f"{ub:.1%}"}, indent=2))
    elif args.cmd == "mcnemar":
        print(json.dumps(mcnemar_exact(args.both_right, args.only_new, args.only_base, args.both_wrong), indent=2))
    elif args.cmd == "verify-trail":
        res = EvalAuditTrail(args.repo.resolve() / ".sci-evals/eval_trail.jsonl").verify()
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            raise SystemExit(1)
    elif args.cmd == "demo":
        with tempfile.TemporaryDirectory() as td:
            suite = ExperimentalEvalSuite(Path(td))
            suite.register_targets(
                costly_error_name="missed_mandatory_fraud_hold",
                measures={"accuracy": {"target": 0.95, "reason": "Must beat legacy keyword router by >=10 pts."}},
                min_costly_error_sample=50,
            )
            records = [
                {"id": f"r{i}", "timestamp": f"2026-10-{10+i:02d}", "category": "none" if i % 4 == 0 else "billing"}
                for i in range(12)
            ]
            lock = suite.split_and_seal_holdout(records, holdout_fraction=0.25, passphrase="demo-seal-passphrase")
            print(json.dumps({"demo_status": "ok", "holdout_lock": lock, "trail": suite.trail.verify()}, indent=2))


if __name__ == "__main__":
    main()
