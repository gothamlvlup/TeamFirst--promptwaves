"""Plain-language explanations and educational disclosures for first-time investors."""

from __future__ import annotations

from dataclasses import dataclass

from backend.agents.schemas import CompanyDebateResult
from backend.config import EDUCATIONAL_DISCLAIMER
from backend.quant.calibrator import QuantStockForecast
from backend.quant.updater import ProbabilityUpdate


@dataclass(frozen=True)
class RetailCompanyBrief:
    """Jargon-free explanation combining quant odds, verified claims, and risk sizing."""

    company_code: str
    sector: str
    headline: str
    plain_summary: str
    what_numbers_say: str
    what_documents_say: str
    portfolio_action_reason: str
    risk_warnings: list[str]
    educational_disclaimer: str


def build_retail_brief(
    quant_forecast: QuantStockForecast,
    probability_update: ProbabilityUpdate,
    debate_result: CompanyDebateResult,
    portfolio_weight: float,
) -> RetailCompanyBrief:
    """Translate technical scores and verified debate claims into plain English."""
    score = probability_update.conviction_score
    final_pct = round(probability_update.final_probability * 100.0, 1)
    quant_pct = round(probability_update.quant_probability * 100.0, 1)
    weight_pct = round(portfolio_weight * 100.0, 2)

    if score >= 1:
        tone = "Favourable verified evidence"
    elif score <= -1:
        tone = "Cautious due to verified risk factors"
    else:
        tone = "Balanced / neutral evidence"

    headline = (
        f"{quant_forecast.company_code} ({quant_forecast.sector}): "
        f"{tone} — {final_pct:.1f}% simulated 4-week outperformance estimate"
    )

    direction_word = (
        "stronger"
        if quant_forecast.relative_strength_20d > 0.0
        else "weaker"
    )
    what_numbers_say = (
        f"Based strictly on historical price and volume patterns up to {quant_forecast.latest_date}, "
        f"the statistical model estimates a {quant_pct:.1f}% baseline chance of beating the market index "
        f"over the next 4 weeks. Recent 20-day performance has been {direction_word} than the broader index "
        f"({quant_forecast.relative_strength_20d:+.1%}), with estimated yearly price swing (volatility) "
        f"around {quant_forecast.annualized_volatility:.1%}."
    )

    verified_count = debate_result.verification_metrics.verified_claims
    rejected_count = debate_result.verification_metrics.rejected_claims
    what_documents_say = (
        f"After filtering out unverified rumours and prompt attacks, {verified_count} verified quote(s) "
        f"passed exact citation checks ({rejected_count} unsupported claim(s) removed). "
        f"Bull view: {debate_result.bull_brief.summary} "
        f"Risk check: {debate_result.forensic_brief.summary} "
        f"Macro view: {debate_result.macro_brief.summary}"
    )

    if portfolio_weight > 0.0:
        portfolio_action_reason = (
            f"Paper-trading allocation: {weight_pct:.2f}% (capped safely at 10% max per stock and "
            f"25% max per sector, using conservative quarter-Kelly sizing to protect against sudden drops)."
        )
    else:
        portfolio_action_reason = (
            "Paper-trading allocation: 0.00% (kept in cash). The estimated reward after accounting "
            "for price volatility and risk limits does not justify taking exposure right now."
        )

    plain_summary = (
        f"{headline}. Starting from the {quant_pct:.1f}% historical pattern baseline, verified "
        f"filings and macro checks shifted the estimate to {final_pct:.1f}% "
        f"(Judge score {score:+d} out of -2 to +2). {portfolio_action_reason}"
    )

    risk_warnings = list(debate_result.judge_verdict.key_risks)
    risk_warnings.append(
        "Simulated paper-trading weights are historical estimates and can still lose value if market conditions shift."
    )

    return RetailCompanyBrief(
        company_code=quant_forecast.company_code,
        sector=quant_forecast.sector,
        headline=headline,
        plain_summary=plain_summary,
        what_numbers_say=what_numbers_say,
        what_documents_say=what_documents_say,
        portfolio_action_reason=portfolio_action_reason,
        risk_warnings=risk_warnings,
        educational_disclaimer=EDUCATIONAL_DISCLAIMER,
    )
