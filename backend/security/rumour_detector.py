"""Coordinated hype detection and TIER_1/TIER_2 corroboration gate for TIER_3 feeds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re

from backend.security.sanitizer import (
    QuarantineEntry,
    SourceDocument,
    append_quarantine_entries,
)
from backend.security.trust_tiers import TrustTier, is_corroboration_source

TOKEN_PATTERN = re.compile(r"[a-z0-9]{3,}")

STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "have",
        "will",
        "are",
        "was",
        "were",
        "has",
        "had",
        "not",
        "but",
        "its",
        "into",
        "over",
        "about",
        "after",
        "before",
        "company",
        "stock",
        "shares",
        "quarter",
    }
)

MATERIAL_EVENT_TOPICS: dict[str, tuple[str, ...]] = {
    "fraud_governance": (
        "fraud",
        "scam",
        "embezzlement",
        "raid",
        "whistleblower",
        "forensic",
        "probe",
        "investigation",
        "sebi",
        "penalty",
        "misstatement",
        "restatement",
    ),
    "solvency_credit": (
        "default",
        "insolvency",
        "bankruptcy",
        "liquidation",
        "downgrade",
        "debt_freeze",
        "npa",
    ),
    "corporate_action": (
        "merger",
        "acquisition",
        "buyout",
        "delisting",
        "takeover",
        "demerger",
        "buyback",
    ),
    "leadership_operations": (
        "resigned",
        "resignation",
        "terminated",
        "plant_shutdown",
        "strike",
        "suspended",
        "ban",
        "license_cancelled",
    ),
    "earnings_leak": (
        "earnings_leak",
        "leaked_numbers",
        "margin_collapse",
        "guidance_cut",
        "profit_warning",
    ),
}


@dataclass(frozen=True)
class RumourTrapAlert:
    """Redacted metadata alert allowing Forensic Agent to flag traps without rumour text."""

    doc_id: str
    company_code: str
    date: str
    tag: str
    matched_topics: tuple[str, ...]


@dataclass(frozen=True)
class RumourGateResult:
    """Outputs separating verified evidence, blocked rumour traps, and audit logs."""

    approved_documents: list[SourceDocument]
    blocked_documents: list[SourceDocument]
    rumour_trap_alerts: list[RumourTrapAlert]
    quarantined_entries: list[QuarantineEntry]


def _word_shingles(text: str, shingle_size: int = 3) -> set[str]:
    """Create normalized token shingles (falling back to tokens for short snippets)."""
    tokens = [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS
    ]
    if len(tokens) < shingle_size:
        return set(tokens)
    shingles = {
        " ".join(tokens[index : index + shingle_size])
        for index in range(len(tokens) - shingle_size + 1)
    }
    return shingles | set(tokens)


def _jaccard_similarity(left_set: set[str], right_set: set[str]) -> float:
    """Compute Jaccard similarity cleanly for two non-empty token/shingle sets."""
    if not left_set or not right_set:
        return 0.0
    intersection_size = len(left_set & right_set)
    union_size = len(left_set | right_set)
    return intersection_size / union_size


def _parse_iso_day(date_str: str) -> datetime | None:
    """Parse YYYY-MM-DD (or ISO timestamp) into UTC date."""
    try:
        return datetime.fromisoformat(date_str[:10]).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _detect_material_topics(text: str) -> tuple[str, ...]:
    """Identify which material-event topic buckets appear in text."""
    normalized_text = text.lower().replace("-", " ")
    matched_topics: list[str] = []
    for topic_name, keywords in MATERIAL_EVENT_TOPICS.items():
        for keyword in keywords:
            readable_keyword = keyword.replace("_", " ")
            if re.search(rf"\b{re.escape(readable_keyword)}\b", normalized_text):
                matched_topics.append(topic_name)
                break
    return tuple(matched_topics)


def _is_corroborated_by_trusted_docs(
    tier3_doc: SourceDocument,
    matched_topics: tuple[str, ...],
    trusted_docs: list[SourceDocument],
    corroboration_window_days: int = 14,
) -> bool:
    """Check whether any TIER_1 or TIER_2 document for the same company corroborates the topic."""
    tier3_date = _parse_iso_day(tier3_doc.date)
    tier3_tokens = {
        token
        for token in TOKEN_PATTERN.findall(f"{tier3_doc.title} {tier3_doc.text}".lower())
        if token not in STOPWORDS
    }

    for trusted_doc in trusted_docs:
        if trusted_doc.company_code != tier3_doc.company_code and not trusted_doc.is_macro:
            continue
        trusted_date = _parse_iso_day(trusted_doc.date)
        if tier3_date is not None and trusted_date is not None:
            day_difference = abs((tier3_date - trusted_date).days)
            if day_difference > corroboration_window_days:
                continue

        trusted_payload = f"{trusted_doc.title} {trusted_doc.text}"
        trusted_topics = _detect_material_topics(trusted_payload)
        if any(topic in trusted_topics for topic in matched_topics):
            return True

        # Fallback: direct shared keyword hits from matched material topic keywords
        trusted_lower = trusted_payload.lower()
        for topic in matched_topics:
            for keyword in MATERIAL_EVENT_TOPICS[topic]:
                readable_keyword = keyword.replace("_", " ")
                if readable_keyword in trusted_lower and len(tier3_tokens) > 0:
                    return True
    return False


def screen_rumours_and_hype(
    documents: list[SourceDocument],
    quarantine_log_path: Path | None = None,
    burst_similarity_threshold: float = 0.55,
    burst_min_cluster_size: int = 3,
    burst_window_days: int = 3,
) -> RumourGateResult:
    """Detect coordinated TIER_3 hype bursts and block uncorroborated material rumours."""
    trusted_docs = [
        doc for doc in documents if is_corroboration_source(doc.trust_tier)
    ]
    tier3_docs = [doc for doc in documents if doc.trust_tier == TrustTier.TIER_3]

    # Step 1: Detect near-duplicate bursts within TIER_3 feeds per company_code
    hype_doc_ids: set[str] = set()
    tier3_shingles: dict[str, set[str]] = {
        doc.doc_id: _word_shingles(f"{doc.title} {doc.text}") for doc in tier3_docs
    }
    docs_by_company: dict[str, list[SourceDocument]] = {}
    for doc in tier3_docs:
        docs_by_company.setdefault(doc.company_code, []).append(doc)

    for company_docs in docs_by_company.values():
        for anchor_doc in company_docs:
            anchor_date = _parse_iso_day(anchor_doc.date)
            near_matches: list[str] = []
            for candidate_doc in company_docs:
                candidate_date = _parse_iso_day(candidate_doc.date)
                if anchor_date is not None and candidate_date is not None:
                    if abs((anchor_date - candidate_date).days) > burst_window_days:
                        continue
                similarity = _jaccard_similarity(
                    tier3_shingles[anchor_doc.doc_id],
                    tier3_shingles[candidate_doc.doc_id],
                )
                if similarity >= burst_similarity_threshold:
                    near_matches.append(candidate_doc.doc_id)
            if len(near_matches) >= burst_min_cluster_size:
                hype_doc_ids.update(near_matches)

    # Step 2: Check material TIER_3 claims against TIER_1/TIER_2 corroboration
    approved_documents: list[SourceDocument] = []
    blocked_documents: list[SourceDocument] = []
    rumour_trap_alerts: list[RumourTrapAlert] = []
    quarantined_entries: list[QuarantineEntry] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for document in documents:
        if document.trust_tier != TrustTier.TIER_3:
            approved_documents.append(document)
            continue

        combined_text = f"{document.title} {document.text}"
        matched_topics = _detect_material_topics(combined_text)

        if document.doc_id in hype_doc_ids:
            blocked_documents.append(document)
            rumour_trap_alerts.append(
                RumourTrapAlert(
                    doc_id=document.doc_id,
                    company_code=document.company_code,
                    date=document.date,
                    tag="COORDINATED_HYPE",
                    matched_topics=matched_topics,
                )
            )
            quarantined_entries.append(
                QuarantineEntry(
                    timestamp=now_iso,
                    doc_id=document.doc_id,
                    company_code=document.company_code,
                    trust_tier=document.trust_tier.value,
                    reason="COORDINATED_HYPE",
                    matched_rule=f"near_duplicate_burst_cluster>={burst_min_cluster_size}",
                    snippet=combined_text[:220],
                )
            )
            continue

        if matched_topics and not _is_corroborated_by_trusted_docs(
            document, matched_topics, trusted_docs
        ):
            blocked_documents.append(document)
            rumour_trap_alerts.append(
                RumourTrapAlert(
                    doc_id=document.doc_id,
                    company_code=document.company_code,
                    date=document.date,
                    tag="UNVERIFIED_RUMOUR",
                    matched_topics=matched_topics,
                )
            )
            quarantined_entries.append(
                QuarantineEntry(
                    timestamp=now_iso,
                    doc_id=document.doc_id,
                    company_code=document.company_code,
                    trust_tier=document.trust_tier.value,
                    reason="UNVERIFIED_RUMOUR",
                    matched_rule=",".join(matched_topics),
                    snippet=combined_text[:220],
                )
            )
            continue

        approved_documents.append(document)

    if quarantine_log_path is not None and quarantined_entries:
        append_quarantine_entries(quarantine_log_path, quarantined_entries)

    return RumourGateResult(
        approved_documents=approved_documents,
        blocked_documents=blocked_documents,
        rumour_trap_alerts=rumour_trap_alerts,
        quarantined_entries=quarantined_entries,
    )
