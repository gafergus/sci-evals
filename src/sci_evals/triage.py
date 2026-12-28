"""Step 0.5: Eval Rigor Triage (Full 12-Step Experimental Evals vs. Standard Engineering Evals)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

EvalMode = Literal["experimental_12_step", "standard_engineering"]


@dataclass
class EvalTriageResult:
    eval_mode: EvalMode
    reasons: list[str]
    required_steps: list[str]
    guidance_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def triage_eval_mode(
    uses_llm_or_stochastic_model: bool,
    has_costly_error: bool,
    open_ended_or_ambiguous_inputs: bool,
    multi_step_tool_use: bool = False,
) -> EvalTriageResult:
    """Decide whether a problem requires full 12-step experimental evals or standard engineering evals.

    The 12-step methodology comes from experimental physical science and data science practice.
    This triage gate checks whether the problem's uncertainty and risk justify the full protocol.
    """
    reasons: list[str] = []
    if uses_llm_or_stochastic_model:
        reasons.append("System relies on a stochastic language model whose outputs vary across runs.")
    if has_costly_error:
        reasons.append("A named costly error requires isolated tracking, attack testing, and minimum sample sizing.")
    if open_ended_or_ambiguous_inputs:
        reasons.append("Inputs are ambiguous or unstructured, so unit tests alone cannot measure real-world accuracy.")
    if multi_step_tool_use:
        reasons.append("Multi-step agentic tool use requires grading both final state and intermediate safeguards.")

    if uses_llm_or_stochastic_model or (has_costly_error and open_ended_or_ambiguous_inputs):
        steps = [
            "1. Pre-register targets, costly error, launch rule, and minimum sample size",
            "2. Time-based split + sealed hold-out lock",
            "3. Build answer key with label provenance and agreement sampling",
            "4. Deterministic outcome graders (partial + strict counts)",
            "5. Score baseline + fallback with paired McNemar test",
            "6. Run 1-change-at-a-time experiments + zero-model replay",
            "7. Read failures, record human rulings, pin regression cases",
            "8. Run attack set + clean controls (model alone vs. full system)",
            "9. Price safeguards via fooled-model ablation",
            "10. Measure run-to-run variation (pass@k and pass^k)",
            "11. Judge sealed hold-out blind, once, with required yes/no fields",
            "12. Apply launch rule and record SHA-256 tamper-evident trail",
        ]
        return EvalTriageResult(
            eval_mode="experimental_12_step",
            reasons=reasons,
            required_steps=steps,
            guidance_note="Full 12-step experimental evals are required before launch.",
        )

    return EvalTriageResult(
        eval_mode="standard_engineering",
        reasons=reasons or ["Deterministic code path with unambiguous inputs and no stochastic model in the loop."],
        required_steps=[
            "1. Contract acceptance criteria",
            "2. Unit and integration test suite",
            "3. Regression tests for confirmed bugs",
            "4. Reproducible verification command before merge",
        ],
        guidance_note="Standard deterministic engineering evals are sufficient; full 12-step hold-out ceremony is not required.",
    )
