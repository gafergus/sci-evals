"""Statistical primitives for scientific experimental evals (zero heavy external dependencies)."""

from __future__ import annotations

import math
from typing import Any


def mcnemar_exact(both_right: int, only_new_right: int, only_base_right: int, both_wrong: int) -> dict[str, Any]:
    """Exact two-sided paired McNemar test comparing new system vs. baseline on identical inputs."""
    n = both_right + only_new_right + only_base_right + both_wrong
    discordant = only_new_right + only_base_right
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(only_new_right, only_base_right)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "only_new_right": only_new_right,
        "only_base_right": only_base_right,
        "discordant": discordant,
        "p_value": p_val,
        "unlikely_by_chance_p05": p_val < 0.05,
        "unlikely_by_chance_p01": p_val < 0.01,
    }


def zero_error_upper_bound(n_cases: int, confidence: float = 0.95) -> float:
    """Exact 95% upper bound on true error rate when 0 errors are observed in n cases: 1 - (1 - conf)^(1/n).

    At n=10 this is ~0.2589 (~26%); for large n it approaches the Rule of Three (3 / n).
    """
    if n_cases <= 0:
        return 1.0
    alpha = 1.0 - confidence
    return 1.0 - (alpha ** (1.0 / n_cases))


def repeat_trial_metrics(trial_results_per_item: list[list[bool]]) -> dict[str, Any]:
    """Compute right-at-least-once (pass@k) and right-every-time (pass^k) over frozen repeat trials."""
    if not trial_results_per_item:
        return {"items": 0, "k": 0, "pass_at_k": 0.0, "pass_pow_k": 0.0}
    k = len(trial_results_per_item[0])
    n = len(trial_results_per_item)
    at_least_once = sum(1 for trials in trial_results_per_item if any(trials))
    every_time = sum(1 for trials in trial_results_per_item if all(trials))
    return {
        "items": n,
        "k": k,
        "right_at_least_once_count": at_least_once,
        "right_every_time_count": every_time,
        "pass_at_k": at_least_once / n,
        "pass_pow_k": every_time / n,
    }


def inter_rater_agreement(judge_a: list[bool], judge_b: list[bool]) -> dict[str, Any]:
    """Compute raw agreement and Cohen's kappa between two independent blind judges."""
    if len(judge_a) != len(judge_b) or not judge_a:
        raise ValueError("Both judges must supply non-empty lists of equal length.")
    n = len(judge_a)
    agree = sum(1 for a, b in zip(judge_a, judge_b) if a == b)
    p_o = agree / n
    a_yes = sum(1 for a in judge_a if a) / n
    b_yes = sum(1 for b in judge_b if b) / n
    p_e = a_yes * b_yes + (1.0 - a_yes) * (1.0 - b_yes)
    kappa = 1.0 if (1.0 - p_e) == 0 else (p_o - p_e) / (1.0 - p_e)
    return {"n": n, "agreements": agree, "agreement_rate": p_o, "cohens_kappa": kappa}
