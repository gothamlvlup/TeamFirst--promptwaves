"""Retail investor explainability, educational guardrails, and Indian language support."""

from backend.explainability.localization import (
    SUPPORTED_LANGUAGES,
    LocalizedBrief,
    localize_retail_brief,
)
from backend.explainability.plain_english import (
    RetailCompanyBrief,
    build_retail_brief,
)

__all__ = [
    "LocalizedBrief",
    "RetailCompanyBrief",
    "SUPPORTED_LANGUAGES",
    "build_retail_brief",
    "localize_retail_brief",
]
