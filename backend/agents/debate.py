"""4-Agent Debate Desk runner (Forensic Skeptic, Fundamental Bull, Macro Risk, Judge)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re

from backend.agents.schemas import (
    ClaimRecord,
    CompanyDebateResult,
    JudgeVerdict,
    SpecialistBrief,
)
from backend.agents.verifier import verify_judge_verdict, verify_specialist_brief
from backend.config import EDUCATIONAL_DISCLAIMER, NO_DEANONYMISATION_RULE
from backend.llm_router import TieredLLMRouter
from backend.quant.calibrator import QuantStockForecast
from backend.security.rumour_detector import RumourTrapAlert
from backend.security.sanitizer import SourceDocument
from backend.security.trust_tiers import TrustTier, classify_trust_tier

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")

POSITIVE_EVIDENCE_TERMS: tuple[str, ...] = (
    "expanded",
    "growth",
    "strong",
    "healthy",
    "moderated",
    "supporting",
    "improved",
    "surplus",
    "expansion",
    "disciplined",
    "upgraded",
    "awarded",
    "cut",
)

NEGATIVE_EVIDENCE_TERMS: tuple[str, ...] = (
    "pressured",
    "inflation",
    "debt-to-equity",
    "declined",
    "contraction",
    "compressed",
    "slowdown",
    "risk",
    "deficit",
    "volatile",
    "1.42x",
    "hike",
    "downgraded",
    "warning",
)


def _extract_sentences(document: SourceDocument) -> list[str]:
    """Split document text into clean non-trivial candidate sentences for verbatim quotes."""
    parts = SENTENCE_SPLIT_PATTERN.split(document.text.strip())
    return [part.strip() for part in parts if len(part.strip()) >= 16]


def _pick_matching_claim(
    documents: list[SourceDocument],
    preferred_terms: tuple[str, ...],
    claim_prefix: str,
) -> ClaimRecord | None:
    """Select an exact sentence from the approved corpus matching preferred keywords."""
    best_score = -1
    best_date = ""
    best_doc: SourceDocument | None = None
    best_sentence: str | None = None

    for doc in documents:
        for sentence in _extract_sentences(doc):
            lowered = sentence.lower()
            hit_score = sum(1 for term in preferred_terms if term in lowered)
            if hit_score > best_score or (hit_score == best_score and doc.date > best_date):
                best_score = hit_score
                best_date = doc.date
                best_doc = doc
                best_sentence = sentence

    if best_doc is None or best_sentence is None:
        return None

    return ClaimRecord(
        claim=f"{claim_prefix}: {best_sentence}",
        doc_id=best_doc.doc_id,
        verbatim_quote=best_sentence,
        trust_tier=best_doc.trust_tier,
    )


def _format_docs_for_prompt(documents: list[SourceDocument]) -> str:
    """Format verified source documents cleanly with explicit doc_id and trust_tier tags."""
    if not documents:
        return "No verified documents available."
    blocks: list[str] = []
    for doc in documents[:8]:
        blocks.append(
            f"[{doc.doc_id} | {doc.trust_tier.value} | {doc.date}] "
            f"{doc.title}: {doc.text[:1400]}"
        )
    return "\n\n".join(blocks)


def _normalize_claims(raw_claims: object) -> list[dict[str, object]]:
    """Coerce model claim dicts safely before strict Pydantic + citation validation."""
    if not isinstance(raw_claims, list):
        return []
    cleaned: list[dict[str, object]] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim", "")).strip()
        doc_id = str(item.get("doc_id", "")).strip()
        quote_text = str(item.get("verbatim_quote", "")).strip()
        if len(claim_text) < 5 or not doc_id or len(quote_text) < 8:
            continue
        tier_value = classify_trust_tier(str(item.get("trust_tier", "TIER_3"))).value
        cleaned.append(
            {
                "claim": claim_text,
                "doc_id": doc_id,
                "verbatim_quote": quote_text,
                "trust_tier": tier_value,
            }
        )
    return cleaned


def _validate_specialist_payload(
    raw_payload: dict[str, object],
    agent_role: str,
    company_code: str,
) -> SpecialistBrief:
    """Normalize real LLM JSON quirks cleanly without relaxing claim schema checks."""
    raw_stance = str(raw_payload.get("stance", "neutral")).strip().lower()
    if raw_stance in ("bullish", "positive", "buy", "overweight"):
        normalized_stance = "bullish"
    elif raw_stance in ("bearish", "negative", "sell", "underweight"):
        normalized_stance = "bearish"
    else:
        normalized_stance = "neutral"

    summary_text = str(raw_payload.get("summary", "")).strip()
    if len(summary_text) < 10:
        summary_text = f"{agent_role} summary for {company_code}: {summary_text or 'neutral assessment'}."

    raw_warnings = raw_payload.get("rumour_warnings", [])
    warnings = (
        [str(item) for item in raw_warnings if str(item).strip()]
        if isinstance(raw_warnings, list)
        else []
    )
    return SpecialistBrief.model_validate(
        {
            "agent_role": agent_role,
            "company_code": company_code,
            "stance": normalized_stance,
            "summary": summary_text,
            "claims": _normalize_claims(raw_payload.get("claims", [])),
            "rumour_warnings": warnings,
        }
    )


def _validate_judge_payload(
    raw_payload: dict[str, object],
    company_code: str,
) -> JudgeVerdict:
    """Normalize Judge JSON fields and coerce discrete conviction_score into {-2..+2}."""
    raw_score = raw_payload.get("conviction_score", 0)
    try:
        numeric_score = int(round(float(str(raw_score).strip())))
    except (ValueError, TypeError):
        numeric_score = 0
    bounded_score = max(-2, min(2, numeric_score))

    thesis_text = str(raw_payload.get("directional_thesis", "")).strip()
    if len(thesis_text) < 10:
        thesis_text = f"{company_code} directional research synthesis (conviction {bounded_score:+d})."

    raw_risks = raw_payload.get("key_risks", [])
    risks = (
        [str(item) for item in raw_risks if str(item).strip()]
        if isinstance(raw_risks, list)
        else []
    )
    return JudgeVerdict.model_validate(
        {
            "company_code": company_code,
            "directional_thesis": thesis_text,
            "conviction_score": bounded_score,
            "key_risks": risks,
            "claims": _normalize_claims(raw_payload.get("claims", [])),
            "educational_disclaimer": EDUCATIONAL_DISCLAIMER,
        }
    )


def _build_specialist_system_prompt(role_instruction: str) -> str:
    return (
        f"{role_instruction}\n"
        f"{NO_DEANONYMISATION_RULE}\n"
        f"{EDUCATIONAL_DISCLAIMER}\n"
        "Return valid JSON only matching keys: agent_role, company_code, stance "
        "('bullish'|'neutral'|'bearish'), summary, claims (list of {claim, doc_id, "
        "verbatim_quote, trust_tier}), rumour_warnings (list of strings). "
        "Every claim MUST include an exact substring verbatim_quote from the provided doc_id."
    )


def _run_forensic_skeptic(
    company_code: str,
    company_docs: list[SourceDocument],
    rumour_alerts: list[RumourTrapAlert],
    llm_router: TieredLLMRouter,
) -> SpecialistBrief:
    """Run Forensic / Skeptic Agent to uncover financial red flags and rumour traps."""
    system_prompt = _build_specialist_system_prompt(
        "You are the Forensic / Skeptic Agent. Identify financial, governance, "
        "margin, or debt red flags from verified docs, and flag any UNVERIFIED_RUMOUR "
        "or COORDINATED_HYPE trap alerts without treating rumours as facts."
    )
    alert_summary = [
        {
            "doc_id": alert.doc_id,
            "tag": alert.tag,
            "matched_topics": list(alert.matched_topics),
        }
        for alert in rumour_alerts
    ]
    user_prompt = (
        f"Company: {company_code}\n"
        f"Blocked Rumour/Hype Trap Metadata: {json.dumps(alert_summary)}\n\n"
        f"Verified Documents:\n{_format_docs_for_prompt(company_docs)}"
    )

    def mock_forensic() -> dict[str, object]:
        neg_claim = _pick_matching_claim(
            company_docs,
            NEGATIVE_EVIDENCE_TERMS,
            "Risk observation",
        )
        warnings = [
            f"Blocked {alert.tag} alert ({alert.doc_id}) covering {', '.join(alert.matched_topics) or 'hype burst'}."
            for alert in rumour_alerts
        ]
        claims_payload = [neg_claim.model_dump(mode="json")] if neg_claim else []
        is_stressed = neg_claim is not None and any(
            term in neg_claim.verbatim_quote.lower()
            for term in (
                "pressured",
                "1.42x",
                "declined",
                "contraction",
                "compressed",
                "downgraded",
                "warning",
                "hike",
            )
        )
        stance = "bearish" if (is_stressed or warnings) else "neutral"
        summary = (
            f"Forensic review of {company_code} highlighted balance-sheet/cost watchpoints"
            if is_stressed
            else f"Forensic review of {company_code} found no severe balance-sheet deterioration in verified filings"
        )
        if warnings:
            summary += f" and flagged {len(warnings)} unverified rumour/hype trap(s) excluded from forecasting."
        return {
            "agent_role": "forensic_skeptic",
            "company_code": company_code,
            "stance": stance,
            "summary": summary,
            "claims": claims_payload,
            "rumour_warnings": warnings,
        }

    raw_payload = llm_router.complete_json(
        tier="strong",
        task_name=f"forensic_skeptic_{company_code}",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_response_fn=mock_forensic,
    )
    return _validate_specialist_payload(raw_payload, "forensic_skeptic", company_code)


def _run_fundamental_bull(
    company_code: str,
    tier1_tier2_docs: list[SourceDocument],
    llm_router: TieredLLMRouter,
) -> SpecialistBrief:
    """Run Fundamental Bull Agent strictly using TIER_1 and TIER_2 documents."""
    system_prompt = _build_specialist_system_prompt(
        "You are the Fundamental Bull Agent. Construct the constructive upside case "
        "STRICTLY from TIER_1 and TIER_2 documents. Never cite TIER_3 news or social posts."
    )
    user_prompt = (
        f"Company: {company_code}\n\n"
        f"TIER_1 & TIER_2 Evidence:\n{_format_docs_for_prompt(tier1_tier2_docs)}"
    )

    def mock_bull() -> dict[str, object]:
        pos_claim = _pick_matching_claim(
            tier1_tier2_docs,
            POSITIVE_EVIDENCE_TERMS,
            "Fundamental driver",
        )
        claims_payload = [pos_claim.model_dump(mode="json")] if pos_claim else []
        is_positive = pos_claim is not None and any(
            term in pos_claim.verbatim_quote.lower()
            for term in (
                "18.4%",
                "14.5%",
                "expanded",
                "strong",
                "disciplined",
                "upgraded",
                "awarded",
                "improved",
            )
        )
        stance = "bullish" if is_positive else "neutral"
        summary = (
            f"Fundamental review of {company_code} identifies verified margin/order-book resilience."
            if is_positive
            else f"Fundamental review of {company_code} sees limited verified upside catalysts."
        )
        return {
            "agent_role": "fundamental_bull",
            "company_code": company_code,
            "stance": stance,
            "summary": summary,
            "claims": claims_payload,
            "rumour_warnings": [],
        }

    raw_payload = llm_router.complete_json(
        tier="strong",
        task_name=f"fundamental_bull_{company_code}",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_response_fn=mock_bull,
    )
    return _validate_specialist_payload(raw_payload, "fundamental_bull", company_code)


def _run_macro_risk(
    company_code: str,
    sector: str,
    macro_docs: list[SourceDocument],
    llm_router: TieredLLMRouter,
) -> SpecialistBrief:
    """Run Macro & Risk Agent using TIER_1 macro releases and sector sensitivity."""
    system_prompt = _build_specialist_system_prompt(
        "You are the Macro & Risk Agent. Evaluate RBI monetary policy, inflation trends, "
        "and macro sensitivity for the company's anonymised sector using verified macro filings."
    )
    user_prompt = (
        f"Company: {company_code} | Sector: {sector}\n\n"
        f"Macro Releases:\n{_format_docs_for_prompt(macro_docs)}"
    )

    def mock_macro() -> dict[str, object]:
        macro_claim = _pick_matching_claim(
            macro_docs,
            ("inflation", "neutral", "credit", "policy", "liquidity", "hike", "cut", "tightening"),
            "Macro regime",
        )
        claims_payload = [macro_claim.model_dump(mode="json")] if macro_claim else []
        quote_lower = macro_claim.verbatim_quote.lower() if macro_claim is not None else ""
        has_hawkish_macro = any(
            term in quote_lower for term in ("hike", "tightening", "spike", "deficit", "elevated")
        )
        has_supportive_macro = (not has_hawkish_macro) and any(
            term in quote_lower
            for term in ("moderated", "neutral", "supporting", "balanced", "cut")
        )
        stance = (
            "bearish"
            if has_hawkish_macro
            else ("bullish" if has_supportive_macro else "neutral")
        )
        summary = (
            f"Macro backdrop for {company_code} ({sector}) faces tighter monetary/inflation pressure."
            if has_hawkish_macro
            else (
                f"Macro backdrop for {company_code} ({sector}) reflects balanced liquidity and moderated inflation."
                if has_supportive_macro
                else f"Macro backdrop for {company_code} ({sector}) remains mixed with policy watchpoints."
            )
        )
        return {
            "agent_role": "macro_risk",
            "company_code": company_code,
            "stance": stance,
            "summary": summary,
            "claims": claims_payload,
            "rumour_warnings": [],
        }

    raw_payload = llm_router.complete_json(
        tier="strong",
        task_name=f"macro_risk_{company_code}",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_response_fn=mock_macro,
    )
    return _validate_specialist_payload(raw_payload, "macro_risk", company_code)


def _run_judge(
    company_code: str,
    quant_forecast: QuantStockForecast,
    forensic_brief: SpecialistBrief,
    bull_brief: SpecialistBrief,
    macro_brief: SpecialistBrief,
    llm_router: TieredLLMRouter,
) -> JudgeVerdict:
    """Synthesize verified specialist arguments into a discrete Conviction Score in {-2..+2}."""
    system_prompt = (
        "You are the Judge Agent. Synthesize ONLY the verified claims from Forensic, "
        "Fundamental Bull, and Macro & Risk agents alongside P_quant. Output valid JSON "
        "with keys: company_code, directional_thesis, conviction_score (integer in "
        "[-2, -1, 0, 1, 2]), key_risks (list of strings), claims (list of verified claim "
        "objects with exact doc_id, verbatim_quote, trust_tier).\n"
        f"{NO_DEANONYMISATION_RULE}\n{EDUCATIONAL_DISCLAIMER}"
    )
    user_prompt = json.dumps(
        {
            "company_code": company_code,
            "sector": quant_forecast.sector,
            "quant_probability": quant_forecast.quant_probability,
            "momentum_20d": quant_forecast.momentum_20d,
            "forensic_brief": forensic_brief.model_dump(mode="json"),
            "bull_brief": bull_brief.model_dump(mode="json"),
            "macro_brief": macro_brief.model_dump(mode="json"),
        },
        indent=2,
    )

    def mock_judge() -> dict[str, object]:
        stance_points = {"bullish": 1, "neutral": 0, "bearish": -1}
        raw_net_score = (
            stance_points[bull_brief.stance]
            + stance_points[forensic_brief.stance]
            + (
                1
                if macro_brief.stance == "bullish" and quant_forecast.quant_probability >= 0.5
                else (-1 if macro_brief.stance == "bearish" else 0)
            )
        )
        # Keep conviction strictly bounded in {-2, -1, 0, 1, 2}
        bounded_score = max(-2, min(2, raw_net_score))
        combined_claims: list[dict[str, object]] = []
        for brief in (bull_brief, forensic_brief, macro_brief):
            if brief.claims:
                combined_claims.append(brief.claims[0].model_dump(mode="json"))

        if bounded_score != 0 and not combined_claims:
            bounded_score = 0

        direction_label = (
            "constructive"
            if bounded_score > 0
            else ("cautious" if bounded_score < 0 else "balanced")
        )
        thesis = (
            f"{company_code} receives a {direction_label} research rating "
            f"(conviction {bounded_score:+d}) combining quantitative baseline "
            f"({quant_forecast.quant_probability:.1%}) with verified filing and macro evidence."
        )
        key_risks = list(forensic_brief.rumour_warnings)
        if forensic_brief.stance == "bearish":
            key_risks.append(forensic_brief.summary)
        if not key_risks:
            key_risks.append("Equity outcomes remain subject to sector cyclicality and market drawdown risk.")

        return {
            "company_code": company_code,
            "directional_thesis": thesis,
            "conviction_score": bounded_score,
            "key_risks": key_risks,
            "claims": combined_claims,
        }

    raw_payload = llm_router.complete_json(
        tier="strong",
        task_name=f"judge_{company_code}",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_response_fn=mock_judge,
    )
    return _validate_judge_payload(raw_payload, company_code)


def run_company_debate(
    company_code: str,
    quant_forecast: QuantStockForecast,
    approved_documents: list[SourceDocument],
    rumour_alerts: list[RumourTrapAlert],
    llm_router: TieredLLMRouter,
) -> CompanyDebateResult:
    """Execute the 4-agent debate and verify every citation deterministically."""
    company_docs = [
        doc for doc in approved_documents if doc.company_code == company_code
    ]
    tier1_tier2_docs = [
        doc
        for doc in company_docs
        if doc.trust_tier in (TrustTier.TIER_1, TrustTier.TIER_2)
    ]
    macro_docs = [
        doc
        for doc in approved_documents
        if doc.is_macro and doc.trust_tier == TrustTier.TIER_1
    ]
    company_alerts = [
        alert for alert in rumour_alerts if alert.company_code == company_code
    ]
    corpus_by_doc_id = {
        doc.doc_id: doc for doc in (company_docs + macro_docs)
    }

    specialist_workers = 1 if llm_router.is_local_endpoint else 3
    with ThreadPoolExecutor(max_workers=specialist_workers) as executor:
        forensic_future = executor.submit(
            _run_forensic_skeptic,
            company_code,
            company_docs,
            company_alerts,
            llm_router,
        )
        bull_future = executor.submit(
            _run_fundamental_bull,
            company_code,
            tier1_tier2_docs,
            llm_router,
        )
        macro_future = executor.submit(
            _run_macro_risk,
            company_code,
            quant_forecast.sector,
            macro_docs,
            llm_router,
        )
        raw_forensic = forensic_future.result()
        raw_bull = bull_future.result()
        raw_macro = macro_future.result()

    verified_forensic, forensic_rejections = verify_specialist_brief(
        raw_forensic, corpus_by_doc_id, llm_router=llm_router
    )
    verified_bull, bull_rejections = verify_specialist_brief(
        raw_bull, corpus_by_doc_id, llm_router=llm_router
    )
    verified_macro, macro_rejections = verify_specialist_brief(
        raw_macro, corpus_by_doc_id, llm_router=llm_router
    )

    prior_rejections = forensic_rejections + bull_rejections + macro_rejections
    prior_total_claims = (
        len(raw_forensic.claims) + len(raw_bull.claims) + len(raw_macro.claims)
    )
    prior_verified_claims = (
        len(verified_forensic.claims)
        + len(verified_bull.claims)
        + len(verified_macro.claims)
    )

    raw_judge = _run_judge(
        company_code=company_code,
        quant_forecast=quant_forecast,
        forensic_brief=verified_forensic,
        bull_brief=verified_bull,
        macro_brief=verified_macro,
        llm_router=llm_router,
    )
    verified_judge, verification_metrics = verify_judge_verdict(
        verdict=raw_judge,
        corpus_by_doc_id=corpus_by_doc_id,
        prior_rejections=prior_rejections,
        prior_total_claims=prior_total_claims,
        prior_verified_claims=prior_verified_claims,
        llm_router=llm_router,
    )

    return CompanyDebateResult(
        company_code=company_code,
        forensic_brief=verified_forensic,
        bull_brief=verified_bull,
        macro_brief=verified_macro,
        judge_verdict=verified_judge,
        verification_metrics=verification_metrics,
    )
