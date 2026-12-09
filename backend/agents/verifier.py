"""Deterministic citation faithfulness, strict fuzzy quote, and entailment verifier."""

from __future__ import annotations

from difflib import SequenceMatcher
import re

from backend.agents.schemas import (
    ClaimRecord,
    JudgeVerdict,
    RejectedClaimAudit,
    SpecialistBrief,
    VerificationMetrics,
)
from backend.config import EDUCATIONAL_DISCLAIMER
from backend.llm_router import TieredLLMRouter
from backend.security.sanitizer import SourceDocument, contains_deanonymisation_signal
from backend.security.trust_tiers import TrustTier

NUMBER_PATTERN = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?=(?:%|x|\b))")
WORD_PATTERN = re.compile(r"[a-z0-9]{3,}")

ENTAILMENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "stood",
        "compared",
        "prior",
        "year",
        "period",
        "driver",
        "observation",
        "regime",
        "fundamental",
        "macro",
        "risk",
        "claim",
        "company",
    }
)

POSITIVE_POLARITY_WORDS: frozenset[str] = frozenset(
    {
        "expanded",
        "expansion",
        "increased",
        "rose",
        "grew",
        "growth",
        "improved",
        "strong",
        "healthy",
        "disciplined",
        "moderated",
        "supporting",
        "balanced",
    }
)

NEGATIVE_POLARITY_WORDS: frozenset[str] = frozenset(
    {
        "compressed",
        "compression",
        "contraction",
        "declined",
        "decreased",
        "dropped",
        "fell",
        "pressured",
        "slowdown",
        "weak",
        "deteriorated",
        "deficit",
        "loss",
    }
)


def _collapse_whitespace(raw_text: str) -> str:
    """Normalize whitespace without altering words or numeric characters."""
    return re.sub(r"\s+", " ", raw_text).strip()


def _extract_numbers(text: str) -> list[str]:
    """Extract numeric literals preserving decimal representation."""
    return NUMBER_PATTERN.findall(text)


def quote_matches_source(
    verbatim_quote: str,
    source_text: str,
    fuzzy_threshold: float = 0.90,
) -> bool:
    """Check whether verbatim_quote appears in source_text via exact or strict fuzzy match."""
    normalized_quote = _collapse_whitespace(verbatim_quote)
    normalized_source = _collapse_whitespace(source_text)
    if normalized_quote.lower() in normalized_source.lower():
        return True

    quote_words = normalized_quote.split(" ")
    source_words = normalized_source.split(" ")
    if len(quote_words) < 3 or len(source_words) < len(quote_words):
        return False

    quote_numbers = _extract_numbers(normalized_quote)
    min_window = max(3, len(quote_words) - 2)
    max_window = min(len(source_words), len(quote_words) + 2)
    best_ratio = 0.0
    best_window_text = ""

    for window_size in range(min_window, max_window + 1):
        for start_idx in range(0, len(source_words) - window_size + 1):
            candidate_window = " ".join(source_words[start_idx : start_idx + window_size])
            similarity = SequenceMatcher(
                None,
                normalized_quote.lower(),
                candidate_window.lower(),
            ).ratio()
            if similarity > best_ratio:
                best_ratio = similarity
                best_window_text = candidate_window

    if best_ratio < fuzzy_threshold:
        return False

    # Strict numeric preservation: fuzzy match cannot change any numbers in the quote
    window_numbers = _extract_numbers(best_window_text)
    return all(num in window_numbers for num in quote_numbers)


def verify_quote_entails_claim(
    claim_text: str,
    verbatim_quote: str,
    llm_router: TieredLLMRouter | None = None,
) -> tuple[bool, str]:
    """Verify that the quoted text actually supports (entails) the stated claim."""
    claim_lower = claim_text.lower()
    quote_lower = verbatim_quote.lower()

    claim_tokens = {
        token for token in WORD_PATTERN.findall(claim_lower) if token not in ENTAILMENT_STOPWORDS
    }
    quote_tokens = {
        token for token in WORD_PATTERN.findall(quote_lower) if token not in ENTAILMENT_STOPWORDS
    }

    # Allow standard financial synonym equivalence (e.g., operating margin <-> EBITDA margin)
    expanded_quote_tokens = set(quote_tokens)
    if "ebitda" in quote_tokens:
        expanded_quote_tokens.add("operating")
    if "cpi" in quote_tokens:
        expanded_quote_tokens.add("inflation")

    if not claim_tokens or len(claim_tokens & expanded_quote_tokens) == 0:
        return False, "entailment_failed_no_topic_overlap"

    # Check directional polarity consistency (expanded vs compressed/declined)
    claim_pos = bool(claim_tokens & POSITIVE_POLARITY_WORDS)
    claim_neg = bool(claim_tokens & NEGATIVE_POLARITY_WORDS)
    quote_pos = bool(quote_tokens & POSITIVE_POLARITY_WORDS)
    quote_neg = bool(quote_tokens & NEGATIVE_POLARITY_WORDS)

    if claim_pos and not claim_neg and quote_neg and not quote_pos:
        return False, "entailment_failed_polarity_contradiction"
    if claim_neg and not claim_pos and quote_pos and not quote_neg:
        return False, "entailment_failed_polarity_contradiction"

    # Numeric entailment: numbers in claim must match quote numbers or derived bps/diff
    quote_num_strings = _extract_numbers(verbatim_quote)
    quote_floats = [float(num_str) for num_str in quote_num_strings]
    derived_bps_values: set[int] = set()
    for first_idx in range(len(quote_floats)):
        for second_idx in range(first_idx + 1, len(quote_floats)):
            diff_bps = round(abs(quote_floats[first_idx] - quote_floats[second_idx]) * 100.0)
            derived_bps_values.add(diff_bps)

    # Also verify "expanded" / "compressed" bps claim matches sign of pair if quote has two numbers
    if len(quote_floats) >= 2 and "bps" in claim_lower:
        delta_first_minus_second = quote_floats[0] - quote_floats[1]
        if claim_pos and delta_first_minus_second <= 0.0:
            return False, "entailment_failed_numeric_direction_mismatch"
        if claim_neg and delta_first_minus_second >= 0.0:
            return False, "entailment_failed_numeric_direction_mismatch"

    for claim_num_str in _extract_numbers(claim_text):
        claim_val = float(claim_num_str)
        matches_direct = any(
            abs(claim_val - q_val) <= 1e-6 for q_val in quote_floats
        )
        matches_bps = "bps" in claim_lower and round(claim_val) in derived_bps_values
        if not matches_direct and not matches_bps:
            return False, "entailment_failed_unsupported_number"

    if llm_router is not None and llm_router.provider != "mock":
        entail_payload = llm_router.complete_json(
            tier="cheap",
            task_name="citation_entailment_check",
            system_prompt=(
                "Determine whether the verbatim_quote directly supports the claim without "
                'contradiction or unsupported numbers. Return JSON: {"entailed": true|false}.'
            ),
            user_prompt=f"Claim: {claim_text}\nVerbatim Quote: {verbatim_quote}",
        )
        if not bool(entail_payload.get("entailed", False)):
            return False, "entailment_failed_llm_check"

    return True, "entailed"


def verify_single_claim(
    claim_record: ClaimRecord,
    agent_role: str,
    target_company_code: str,
    corpus_by_doc_id: dict[str, SourceDocument],
    min_quote_chars: int = 12,
    llm_router: TieredLLMRouter | None = None,
) -> tuple[bool, str]:
    """Deterministically verify doc_id, tier, verbatim/fuzzy quote, and entailment."""
    if contains_deanonymisation_signal(claim_record.claim) or contains_deanonymisation_signal(
        claim_record.verbatim_quote
    ):
        return False, "deanonymisation_violation"

    source_doc = corpus_by_doc_id.get(claim_record.doc_id)
    if source_doc is None:
        return False, "missing_or_quarantined_doc_id"

    if not source_doc.is_macro and source_doc.company_code != target_company_code:
        return False, "cross_company_doc_id_mismatch"

    if claim_record.trust_tier != source_doc.trust_tier:
        return False, "trust_tier_mismatch"

    if agent_role == "fundamental_bull" and source_doc.trust_tier not in (
        TrustTier.TIER_1,
        TrustTier.TIER_2,
    ):
        return False, "bull_agent_restricted_to_tier1_or_tier2"

    normalized_quote = _collapse_whitespace(claim_record.verbatim_quote)
    if len(normalized_quote) < min_quote_chars:
        return False, "quote_too_short"

    full_source_text = f"{source_doc.title} {source_doc.text}"
    if not quote_matches_source(normalized_quote, full_source_text):
        return False, "verbatim_quote_not_found_in_source"

    entailed, entail_reason = verify_quote_entails_claim(
        claim_record.claim,
        normalized_quote,
        llm_router=llm_router,
    )
    if not entailed:
        return False, entail_reason

    return True, "verified"


def verify_specialist_brief(
    brief: SpecialistBrief,
    corpus_by_doc_id: dict[str, SourceDocument],
    llm_router: TieredLLMRouter | None = None,
) -> tuple[SpecialistBrief, list[RejectedClaimAudit]]:
    """Strip any unverified or unentailed claims before passing to Judge or UI."""
    verified_claims: list[ClaimRecord] = []
    rejections: list[RejectedClaimAudit] = []

    for claim_record in brief.claims:
        is_valid, reason = verify_single_claim(
            claim_record=claim_record,
            agent_role=brief.agent_role,
            target_company_code=brief.company_code,
            corpus_by_doc_id=corpus_by_doc_id,
            llm_router=llm_router,
        )
        if is_valid:
            verified_claims.append(claim_record)
        else:
            rejections.append(
                RejectedClaimAudit(
                    agent_role=brief.agent_role,
                    doc_id=claim_record.doc_id,
                    claim=claim_record.claim,
                    reason=reason,
                )
            )

    safe_summary = (
        "Summary withheld by anti-de-anonymisation policy."
        if contains_deanonymisation_signal(brief.summary)
        else brief.summary
    )
    sanitized_brief = brief.model_copy(
        update={
            "summary": safe_summary,
            "claims": verified_claims,
        }
    )
    return sanitized_brief, rejections


def verify_judge_verdict(
    verdict: JudgeVerdict,
    corpus_by_doc_id: dict[str, SourceDocument],
    prior_rejections: list[RejectedClaimAudit],
    prior_total_claims: int,
    prior_verified_claims: int,
    llm_router: TieredLLMRouter | None = None,
) -> tuple[JudgeVerdict, VerificationMetrics]:
    """Verify Judge claims (quote + entailment) and neutralize conviction if ungrounded."""
    verified_judge_claims: list[ClaimRecord] = []
    all_rejections = list(prior_rejections)

    for claim_record in verdict.claims:
        is_valid, reason = verify_single_claim(
            claim_record=claim_record,
            agent_role="judge",
            target_company_code=verdict.company_code,
            corpus_by_doc_id=corpus_by_doc_id,
            llm_router=llm_router,
        )
        if is_valid:
            verified_judge_claims.append(claim_record)
        else:
            all_rejections.append(
                RejectedClaimAudit(
                    agent_role="judge",
                    doc_id=claim_record.doc_id,
                    claim=claim_record.claim,
                    reason=reason,
                )
            )

    neutralized = False
    final_score = verdict.conviction_score
    if final_score != 0 and len(verified_judge_claims) == 0:
        final_score = 0
        neutralized = True

    safe_thesis = (
        "Thesis withheld by anti-de-anonymisation policy; conviction neutralized."
        if contains_deanonymisation_signal(verdict.directional_thesis)
        else verdict.directional_thesis
    )
    if safe_thesis != verdict.directional_thesis:
        final_score = 0
        neutralized = True

    verified_verdict = verdict.model_copy(
        update={
            "directional_thesis": safe_thesis,
            "conviction_score": final_score,
            "claims": verified_judge_claims,
            "educational_disclaimer": EDUCATIONAL_DISCLAIMER,
        }
    )

    total_claims = prior_total_claims + len(verdict.claims)
    verified_total = prior_verified_claims + len(verified_judge_claims)
    rejected_total = len(all_rejections)
    faithfulness_rate = (
        round(verified_total / total_claims, 4) if total_claims > 0 else 1.0
    )

    metrics = VerificationMetrics(
        total_claims=total_claims,
        verified_claims=verified_total,
        rejected_claims=rejected_total,
        faithfulness_rate=faithfulness_rate,
        judge_score_neutralized=neutralized,
        rejections=all_rejections,
    )
    return verified_verdict, metrics
