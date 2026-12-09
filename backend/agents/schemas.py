"""Strict Pydantic schemas for the 4-agent debate desk and citation verifier."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator

from backend.config import EDUCATIONAL_DISCLAIMER
from backend.security.trust_tiers import TrustTier


class ClaimRecord(BaseModel):
    """Atomic evidence-backed claim matching the SPEC.md required JSON schema."""

    claim: str = Field(min_length=5)
    doc_id: str = Field(min_length=1)
    verbatim_quote: str = Field(min_length=8)
    trust_tier: TrustTier


class SpecialistBrief(BaseModel):
    """Structured output required from Forensic, Fundamental Bull, and Macro agents."""

    agent_role: Literal["forensic_skeptic", "fundamental_bull", "macro_risk"]
    company_code: str = Field(min_length=1)
    stance: Literal["bullish", "neutral", "bearish"]
    summary: str = Field(min_length=10)
    claims: list[ClaimRecord] = Field(default_factory=list)
    rumour_warnings: list[str] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    """Final synthesis output from the Judge Agent."""

    company_code: str = Field(min_length=1)
    directional_thesis: str = Field(min_length=10)
    conviction_score: int
    key_risks: list[str] = Field(default_factory=list)
    claims: list[ClaimRecord] = Field(default_factory=list)
    educational_disclaimer: str = EDUCATIONAL_DISCLAIMER

    @field_validator("conviction_score")
    @classmethod
    def validate_conviction_score(cls, raw_score: int) -> int:
        if isinstance(raw_score, bool) or raw_score not in (-2, -1, 0, 1, 2):
            raise ValueError("conviction_score must be an integer in {-2, -1, 0, 1, 2}")
        return raw_score


class RejectedClaimAudit(BaseModel):
    """Audit record explaining why an unfaithful or unsourced claim was stripped."""

    agent_role: str
    doc_id: str
    claim: str
    reason: str


class VerificationMetrics(BaseModel):
    """Aggregate citation faithfulness statistics for a company debate run."""

    total_claims: int
    verified_claims: int
    rejected_claims: int
    faithfulness_rate: float
    judge_score_neutralized: bool = False
    rejections: list[RejectedClaimAudit] = Field(default_factory=list)


class CompanyDebateResult(BaseModel):
    """Verified multi-agent debate package consumed by log-odds updater and UX."""

    company_code: str
    forensic_brief: SpecialistBrief
    bull_brief: SpecialistBrief
    macro_brief: SpecialistBrief
    judge_verdict: JudgeVerdict
    verification_metrics: VerificationMetrics
