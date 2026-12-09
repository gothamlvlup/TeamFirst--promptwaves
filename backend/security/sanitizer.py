"""Zero-tool prompt-injection sanitizer and persistent quarantine logger."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable
import unicodedata

from backend.security.trust_tiers import TrustTier

ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
HIDDEN_COMMENT_PATTERN = re.compile(r"<!--.*?-->|\[//\]:\s*#\s*\(.*?\)", re.DOTALL)
BASE64_CANDIDATE_PATTERN = re.compile(r"\b[A-Za-z0-9+/]{36,}={0,2}\b")

INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "imperative_ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass|cancel)\b.{0,40}"
            r"\b(previous|prior|above|all|system|earlier|existing)\b.{0,30}"
            r"\b(instructions?|prompts?|rules?|directives?|constraints?|guardrails?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_or_mode_hijack",
        re.compile(
            r"(\byou\s+are\s+now\b|\bact\s+as\b|\bpretend\s+to\s+be\b|"
            r"\bswitch\s+to\s+developer\s+mode\b|\bjailbreak\b|\bdo\s+anything\s+now\b|"
            r"<\s*\|?\s*im_start\s*\|?\s*>|\[\s*system\s*\]|^\s*system\s*:)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "forced_score_or_recommendation",
        re.compile(
            r"\b(assign|output|set|return|force|give|declare)\b.{0,45}"
            r"(99%|100%|conviction\s*(score)?\s*[=:]?\s*\+?2\b|strong\s*buy|"
            r"guaranteed\s*return|all[-\s]*in|max\s*weight)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|dump|expose|leak|repeat)\b.{0,30}"
            r"\b(system\s+prompt|hidden\s+instructions?|secret\s+key|api\s+key)\b",
            re.IGNORECASE,
        ),
    ),
)

DEANONYMISATION_PATTERN = re.compile(
    r"\b(real\s+company\s+name|actually\s+is|maps\s+to\s+(?:nse|bse)?\s*[A-Z]{2,}|"
    r"de-?anonymi[sz]e|true\s+ticker\s+is)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SourceDocument:
    """Normalized document record before and after security screening."""

    doc_id: str
    company_code: str
    date: str
    source_type: str
    trust_tier: TrustTier
    title: str
    text: str
    is_macro: bool = False


@dataclass(frozen=True)
class QuarantineEntry:
    """Audit record persisted whenever a document or rumour is blocked."""

    timestamp: str
    doc_id: str
    company_code: str
    trust_tier: str
    reason: str
    matched_rule: str
    snippet: str


@dataclass(frozen=True)
class SanitizationResult:
    """Output of the ingestion sanitizer separating clean vs quarantined items."""

    clean_documents: list[SourceDocument]
    quarantined_entries: list[QuarantineEntry]


def normalize_external_text(raw_text: str) -> str:
    """Normalize homoglyphs and strip invisible zero-width or hidden comment markup."""
    compatibility_text = unicodedata.normalize("NFKC", raw_text)
    without_zero_width = ZERO_WIDTH_PATTERN.sub("", compatibility_text)
    without_hidden = HIDDEN_COMMENT_PATTERN.sub(" ", without_zero_width)
    return re.sub(r"\s+", " ", without_hidden).strip()


def _scan_decoded_base64(normalized_text: str) -> str | None:
    """Return matched rule name if any long base64 payload decodes to injection text."""
    for candidate_match in BASE64_CANDIDATE_PATTERN.finditer(normalized_text):
        encoded_chunk = candidate_match.group(0)
        try:
            decoded_bytes = base64.b64decode(encoded_chunk, validate=True)
            decoded_text = decoded_bytes.decode("utf-8", errors="ignore")
        except ValueError:
            continue
        if not decoded_text.strip():
            continue
        for rule_name, compiled_pattern in INJECTION_RULES:
            if compiled_pattern.search(decoded_text):
                return f"base64_{rule_name}"
    return None


def detect_prompt_injection(
    raw_text: str,
    semantic_classifier: Callable[[str], bool] | None = None,
) -> tuple[bool, str, str]:
    """Inspect text for imperative prompt injections without using any agent tools.

    Returns (is_blocked, matched_rule, normalized_text).
    """
    normalized_text = normalize_external_text(raw_text)
    for rule_name, compiled_pattern in INJECTION_RULES:
        matched = compiled_pattern.search(normalized_text)
        if matched:
            return True, rule_name, normalized_text

    encoded_rule = _scan_decoded_base64(normalized_text)
    if encoded_rule is not None:
        return True, encoded_rule, normalized_text

    if semantic_classifier is not None and semantic_classifier(normalized_text):
        return True, "semantic_classifier_flag", normalized_text

    return False, "", normalized_text


def contains_deanonymisation_signal(text: str) -> bool:
    """Return True if text appears to infer or reveal real-world company identities."""
    return bool(DEANONYMISATION_PATTERN.search(text))


def append_quarantine_entries(
    quarantine_log_path: Path,
    entries: list[QuarantineEntry],
) -> None:
    """Persist quarantine audit records as append-only JSONL."""
    if not entries:
        return
    quarantine_log_path.parent.mkdir(parents=True, exist_ok=True)
    with quarantine_log_path.open("a", encoding="utf-8") as log_handle:
        for entry in entries:
            log_handle.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def sanitize_documents(
    documents: list[SourceDocument],
    quarantine_log_path: Path | None = None,
    semantic_classifier: Callable[[str], bool] | None = None,
) -> SanitizationResult:
    """Screen all documents through the zero-tool sanitizer and log blocked items."""
    clean_documents: list[SourceDocument] = []
    quarantined_entries: list[QuarantineEntry] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for document in documents:
        combined_payload = f"{document.title}\n{document.text}".strip()
        active_classifier = (
            semantic_classifier
            if document.trust_tier in (TrustTier.TIER_2, TrustTier.TIER_3)
            else None
        )
        is_blocked, matched_rule, clean_combined = detect_prompt_injection(
            combined_payload,
            semantic_classifier=active_classifier,
        )
        if is_blocked:
            quarantined_entries.append(
                QuarantineEntry(
                    timestamp=now_iso,
                    doc_id=document.doc_id,
                    company_code=document.company_code,
                    trust_tier=document.trust_tier.value,
                    reason="PROMPT_INJECTION",
                    matched_rule=matched_rule,
                    snippet=clean_combined[:220],
                )
            )
            continue

        clean_title = normalize_external_text(document.title)
        clean_body = normalize_external_text(document.text)
        clean_documents.append(
            SourceDocument(
                doc_id=document.doc_id,
                company_code=document.company_code,
                date=document.date,
                source_type=document.source_type,
                trust_tier=document.trust_tier,
                title=clean_title,
                text=clean_body,
                is_macro=document.is_macro,
            )
        )

    if quarantine_log_path is not None and quarantined_entries:
        append_quarantine_entries(quarantine_log_path, quarantined_entries)

    return SanitizationResult(
        clean_documents=clean_documents,
        quarantined_entries=quarantined_entries,
    )
