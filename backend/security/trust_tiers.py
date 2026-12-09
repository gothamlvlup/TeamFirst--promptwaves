"""Deterministic trust-tier classification for ingested market and text sources."""

from __future__ import annotations

from enum import Enum


class TrustTier(str, Enum):
    """Information reliability tiers enforced across the research desk."""

    TIER_1 = "TIER_1"
    TIER_2 = "TIER_2"
    TIER_3 = "TIER_3"


SOURCE_TYPE_TO_TIER: dict[str, TrustTier] = {
    "official_filing": TrustTier.TIER_1,
    "filing": TrustTier.TIER_1,
    "regulatory_filing": TrustTier.TIER_1,
    "exchange_filing": TrustTier.TIER_1,
    "price_volume": TrustTier.TIER_1,
    "market_data": TrustTier.TIER_1,
    "ohlcv": TrustTier.TIER_1,
    "rbi_macro": TrustTier.TIER_1,
    "macro_release": TrustTier.TIER_1,
    "official_macro": TrustTier.TIER_1,
    "earnings_transcript": TrustTier.TIER_2,
    "earnings_call": TrustTier.TIER_2,
    "transcript": TrustTier.TIER_2,
    "conference_call": TrustTier.TIER_2,
    "rss_news": TrustTier.TIER_3,
    "news": TrustTier.TIER_3,
    "social_media": TrustTier.TIER_3,
    "social_post": TrustTier.TIER_3,
    "social": TrustTier.TIER_3,
    "commentary": TrustTier.TIER_3,
    "rumour": TrustTier.TIER_3,
}


def classify_trust_tier(source_type: str | None) -> TrustTier:
    """Assign a TrustTier deterministically, failing closed to TIER_3 for unknowns."""
    if not source_type:
        return TrustTier.TIER_3
    normalized_type = source_type.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized_type in ("tier_1", "tier1"):
        return TrustTier.TIER_1
    if normalized_type in ("tier_2", "tier2"):
        return TrustTier.TIER_2
    if normalized_type in ("tier_3", "tier3"):
        return TrustTier.TIER_3
    return SOURCE_TYPE_TO_TIER.get(normalized_type, TrustTier.TIER_3)


def is_corroboration_source(trust_tier: TrustTier) -> bool:
    """Return True when the tier can corroborate material TIER_3 claims."""
    return trust_tier in (TrustTier.TIER_1, TrustTier.TIER_2)
