"""sci-evals: 12-Step Scientific Experimental Evaluation Engine for LLM & Stochastic Systems."""

from sci_evals.engine import ExperimentalEvalSuite
from sci_evals.stats import inter_rater_agreement, mcnemar_exact, repeat_trial_metrics, zero_error_upper_bound
from sci_evals.trail import EvalAuditTrail
from sci_evals.triage import EvalTriageResult, triage_eval_mode

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EvalAuditTrail",
    "EvalTriageResult",
    "ExperimentalEvalSuite",
    "inter_rater_agreement",
    "mcnemar_exact",
    "repeat_trial_metrics",
    "triage_eval_mode",
    "zero_error_upper_bound",
]
