"""Bounded log-odds probability updater combining P_quant and Judge conviction score."""

from __future__ import annotations

from dataclasses import dataclass
import math

VALID_CONVICTION_SCORES: frozenset[int] = frozenset({-2, -1, 0, 1, 2})


@dataclass(frozen=True)
class ProbabilityUpdate:
    """Audit record of bounded log-odds update from quant baseline to final probability."""

    company_code: str
    quant_probability: float
    conviction_score: int
    alpha_weight: float
    logit_quant: float
    logit_final: float
    final_probability: float


def update_probability_log_odds(
    company_code: str,
    quant_probability: float,
    conviction_score: int,
    alpha_weight: float = 0.25,
    probability_floor: float = 0.02,
    probability_ceiling: float = 0.98,
) -> ProbabilityUpdate:
    """Compute P_final via bounded log-odds update using discrete score in {-2..+2}."""
    if conviction_score not in VALID_CONVICTION_SCORES or isinstance(conviction_score, bool):
        raise ValueError(
            f"conviction_score must be one of {-2, -1, 0, 1, 2}; got {conviction_score!r}"
        )
    if alpha_weight < 0.0 or alpha_weight > 1.0:
        raise ValueError(f"alpha_weight must be within [0.0, 1.0]; got {alpha_weight}")

    bounded_quant = min(max(float(quant_probability), probability_floor), probability_ceiling)
    logit_quant = math.log(bounded_quant / (1.0 - bounded_quant))
    logit_final = logit_quant + alpha_weight * float(conviction_score)
    final_probability = 1.0 / (1.0 + math.exp(-logit_final))

    return ProbabilityUpdate(
        company_code=company_code,
        quant_probability=round(bounded_quant, 6),
        conviction_score=conviction_score,
        alpha_weight=alpha_weight,
        logit_quant=round(logit_quant, 6),
        logit_final=round(logit_final, 6),
        final_probability=round(final_probability, 6),
    )
