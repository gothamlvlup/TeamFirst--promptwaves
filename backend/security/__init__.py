"""Security firewall: trust-tier tagging, prompt-injection sanitization, rumour gating."""

from backend.security.rumour_detector import (
    RumourGateResult,
    RumourTrapAlert,
    screen_rumours_and_hype,
)
from backend.security.sanitizer import (
    QuarantineEntry,
    SanitizationResult,
    SourceDocument,
    contains_deanonymisation_signal,
    detect_prompt_injection,
    normalize_external_text,
    sanitize_documents,
)
from backend.security.trust_tiers import (
    TrustTier,
    classify_trust_tier,
    is_corroboration_source,
)

__all__ = [
    "QuarantineEntry",
    "RumourGateResult",
    "RumourTrapAlert",
    "SanitizationResult",
    "SourceDocument",
    "TrustTier",
    "classify_trust_tier",
    "contains_deanonymisation_signal",
    "detect_prompt_injection",
    "is_corroboration_source",
    "normalize_external_text",
    "sanitize_documents",
    "screen_rumours_and_hype",
]
