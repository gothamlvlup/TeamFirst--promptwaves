"""Multi-agent debate desk and deterministic citation verifier."""

from backend.agents.debate import run_company_debate
from backend.agents.schemas import (
    ClaimRecord,
    CompanyDebateResult,
    JudgeVerdict,
    RejectedClaimAudit,
    SpecialistBrief,
    VerificationMetrics,
)
from backend.agents.verifier import (
    quote_matches_source,
    verify_judge_verdict,
    verify_quote_entails_claim,
    verify_single_claim,
    verify_specialist_brief,
)

__all__ = [
    "ClaimRecord",
    "CompanyDebateResult",
    "JudgeVerdict",
    "RejectedClaimAudit",
    "SpecialistBrief",
    "VerificationMetrics",
    "quote_matches_source",
    "run_company_debate",
    "verify_judge_verdict",
    "verify_quote_entails_claim",
    "verify_single_claim",
    "verify_specialist_brief",
]
