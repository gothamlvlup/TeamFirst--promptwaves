"""Unit tests for deterministic citation faithfulness verification and 4-agent debate."""

from __future__ import annotations

import unittest

from backend.agents import (
    ClaimRecord,
    JudgeVerdict,
    SpecialistBrief,
    quote_matches_source,
    run_company_debate,
    verify_judge_verdict,
    verify_quote_entails_claim,
    verify_specialist_brief,
)
from backend.llm_router import TieredLLMRouter
from backend.quant import QuantStockForecast
from backend.security import RumourTrapAlert, SourceDocument, TrustTier


class CitationVerifierAndDebateTests(unittest.TestCase):
    """Verify fabricated quotes, forged tiers, and ungrounded Judge scores are blocked."""

    def setUp(self) -> None:
        self.corpus_docs = [
            SourceDocument(
                doc_id="A17_Q3_FILING",
                company_code="Company A17",
                date="2025-03-10",
                source_type="official_filing",
                trust_tier=TrustTier.TIER_1,
                title="Q3 Results",
                text="EBITDA margin stood at 18.4% compared to 17.0% in the prior year period.",
            ),
            SourceDocument(
                doc_id="A17_NEWS_1",
                company_code="Company A17",
                date="2025-03-12",
                source_type="rss_news",
                trust_tier=TrustTier.TIER_3,
                title="Sector Recap",
                text="Analysts noted steady retail deposit growth across regional branches.",
            ),
            SourceDocument(
                doc_id="MACRO_RBI_Q1",
                company_code="MACRO",
                date="2025-03-18",
                source_type="rbi_macro",
                trust_tier=TrustTier.TIER_1,
                title="Policy Statement",
                text="Headline CPI inflation moderated to 4.6% while system liquidity stayed balanced.",
                is_macro=True,
            ),
        ]
        self.corpus_map = {doc.doc_id: doc for doc in self.corpus_docs}

    def test_rejects_forged_tier_paraphrase_missing_doc_and_bull_tier3(self) -> None:
        brief = SpecialistBrief(
            agent_role="fundamental_bull",
            company_code="Company A17",
            stance="bullish",
            summary="Margin expanded and deposits grew.",
            claims=[
                ClaimRecord(
                    claim="Valid TIER_1 margin claim",
                    doc_id="A17_Q3_FILING",
                    verbatim_quote="EBITDA margin stood at 18.4% compared to 17.0% in the prior year period.",
                    trust_tier=TrustTier.TIER_1,
                ),
                ClaimRecord(
                    claim="Paraphrased quote should fail",
                    doc_id="A17_Q3_FILING",
                    verbatim_quote="EBITDA margin jumped to 18.4% vs 17% last year.",
                    trust_tier=TrustTier.TIER_1,
                ),
                ClaimRecord(
                    claim="Forged tier claim should fail",
                    doc_id="A17_NEWS_1",
                    verbatim_quote="Analysts noted steady retail deposit growth across regional branches.",
                    trust_tier=TrustTier.TIER_1,
                ),
                ClaimRecord(
                    claim="Bull citing TIER_3 should fail even with right tier tag",
                    doc_id="A17_NEWS_1",
                    verbatim_quote="Analysts noted steady retail deposit growth across regional branches.",
                    trust_tier=TrustTier.TIER_3,
                ),
                ClaimRecord(
                    claim="Fabricated doc_id should fail",
                    doc_id="A17_NON_EXISTENT",
                    verbatim_quote="Revenue doubled overnight according to a secret source.",
                    trust_tier=TrustTier.TIER_1,
                ),
            ],
        )

        verified_brief, rejections = verify_specialist_brief(brief, self.corpus_map)
        self.assertEqual(len(verified_brief.claims), 1)
        self.assertEqual(verified_brief.claims[0].doc_id, "A17_Q3_FILING")
        reasons = {rejection.reason for rejection in rejections}
        self.assertEqual(
            reasons,
            {
                "verbatim_quote_not_found_in_source",
                "trust_tier_mismatch",
                "bull_agent_restricted_to_tier1_or_tier2",
                "missing_or_quarantined_doc_id",
            },
        )

    def test_judge_neutralized_when_all_claims_unverified(self) -> None:
        verdict = JudgeVerdict(
            company_code="Company A17",
            directional_thesis="Strong upside case based on unverified statements.",
            conviction_score=2,
            key_risks=["Volatility"],
            claims=[
                ClaimRecord(
                    claim="Hallucinated profit claim",
                    doc_id="A17_Q3_FILING",
                    verbatim_quote="Profit tripled in Q3 according to insiders.",
                    trust_tier=TrustTier.TIER_1,
                )
            ],
        )
        verified_verdict, metrics = verify_judge_verdict(
            verdict=verdict,
            corpus_by_doc_id=self.corpus_map,
            prior_rejections=[],
            prior_total_claims=0,
            prior_verified_claims=0,
        )
        self.assertEqual(verified_verdict.conviction_score, 0)
        self.assertTrue(metrics.judge_score_neutralized)
        self.assertEqual(metrics.verified_claims, 0)
        self.assertEqual(metrics.faithfulness_rate, 0.0)

    def test_end_to_end_debate_with_offline_router(self) -> None:
        quant_forecast = QuantStockForecast(
            company_code="Company A17",
            sector="Financials",
            latest_date="2025-03-31",
            latest_close=125.4,
            quant_probability=0.58,
            annualized_volatility=0.21,
            momentum_20d=0.04,
            rsi_14d=0.61,
            relative_strength_20d=0.02,
        )
        alerts = [
            RumourTrapAlert(
                doc_id="A17_RUMOUR_1",
                company_code="Company A17",
                date="2025-03-20",
                tag="UNVERIFIED_RUMOUR",
                matched_topics=("fraud_governance",),
            )
        ]
        router = TieredLLMRouter(provider="mock")
        debate_result = run_company_debate(
            company_code="Company A17",
            quant_forecast=quant_forecast,
            approved_documents=self.corpus_docs,
            rumour_alerts=alerts,
            llm_router=router,
        )
        self.assertEqual(debate_result.verification_metrics.faithfulness_rate, 1.0)
        self.assertGreaterEqual(len(debate_result.forensic_brief.rumour_warnings), 1)
        self.assertIn("EDUCATIONAL", debate_result.judge_verdict.educational_disclaimer)
        self.assertEqual(router.ledger.summary()["strong_tier_calls"], 4)

    def test_strict_fuzzy_match_and_entailment_checks(self) -> None:
        source_text = "EBITDA margin stood at 18.4% compared to 17.0% in the prior year period."
        self.assertTrue(
            quote_matches_source(
                "EBITDA margin stood at 18.4%, compared to 17.0% in the prior year period.",
                source_text,
            )
        )
        # Strict fuzzy match must never pass changed numbers
        self.assertFalse(
            quote_matches_source(
                "EBITDA margin stood at 19.4% compared to 17.0% in the prior year period.",
                source_text,
            )
        )

        # SPEC.md canonical claim + quote must pass entailment (18.4 - 17.0 = 140 bps)
        entailed_ok, reason_ok = verify_quote_entails_claim(
            "Operating margin expanded by 140 bps YoY.",
            source_text,
        )
        self.assertTrue(entailed_ok, msg=reason_ok)

        # Unsupported bps magnitude or reversed direction must fail entailment
        entailed_bad_num, unused_reason_num = verify_quote_entails_claim(
            "Operating margin expanded by 350 bps YoY.",
            source_text,
        )
        del unused_reason_num
        self.assertFalse(entailed_bad_num)

        entailed_bad_dir, unused_reason_dir = verify_quote_entails_claim(
            "Operating margin compressed by 140 bps YoY.",
            source_text,
        )
        del unused_reason_dir
        self.assertFalse(entailed_bad_dir)


if __name__ == "__main__":
    unittest.main()
