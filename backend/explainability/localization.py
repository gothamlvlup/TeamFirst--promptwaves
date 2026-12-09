"""Indian language localization and voice script helper routed via the cheap LLM tier."""

from __future__ import annotations

from dataclasses import dataclass

from backend.config import EDUCATIONAL_DISCLAIMER, NO_DEANONYMISATION_RULE
from backend.explainability.plain_english import RetailCompanyBrief
from backend.llm_router import TieredLLMRouter

SUPPORTED_LANGUAGES: dict[str, tuple[str, str]] = {
    "en": ("English", "en-IN"),
    "hi": ("Hindi (हिन्दी)", "hi-IN"),
    "ml": ("Malayalam (മലയാളം)", "ml-IN"),
    "ta": ("Tamil (தமிழ்)", "ta-IN"),
    "mr": ("Marathi (मराठी)", "mr-IN"),
    "te": ("Telugu (తెలుగు)", "te-IN"),
}

LOCAL_TEMPLATES: dict[str, dict[str, str]] = {
    "hi": {
        "intro": "शैक्षिक एवं पेपर-ट्रेडिंग सारांश (निवेश सलाह नहीं):",
        "risk": "चेतावनी: यह केवल अभ्यास और शिक्षा के लिए है; किसी भी रिटर्न की गारंटी नहीं है।",
    },
    "ml": {
        "intro": "വിദ്യാഭ്യാസത്തിനും പേപ്പർ-ട്രേഡിംഗിനുമുള്ള സംഗ്രഹം (നിക്ഷേപ ഉപദേശമല്ല):",
        "risk": "മുന്നറിയിപ്പ്: ഇത് പഠനത്തിനും പരിശീലനത്തിനും മാത്രമുള്ളതാണ്; ലാഭത്തിന് യാതൊരു ഉറപ്പുമില്ല.",
    },
    "mr": {
        "intro": "शैक्षणिक व पेपर-ट्रेडिंग सारांश (गुंतवणूक सल्ला नाही):",
        "risk": "सूचना: हे केवळ शिक्षणासाठी आहे; कोणताही परतावा निश्चित नाही.",
    },
    "ta": {
        "intro": "கல்வி மற்றும் பேப்பர்-டிரேடிங் சுருக்கம் (முதலீட்டு ஆலோசனை அல்ல):",
        "risk": "எச்சரிக்கை: இது கல்விக்காக மட்டுமே; எந்த லாபத்திற்கும் உத்தரவாதம் இல்லை.",
    },
    "te": {
        "intro": "విద్య మరియు పేపర్-ట్రేడింగ్ సారాంశం (పెట్టుబడి సలహా కాదు):",
        "risk": "గమనిక: ఇది కేవలం అవగాహన కోసం మాత్రమే; రాబడికి ఎటువంటి హామీ లేదు.",
    },
}


@dataclass(frozen=True)
class LocalizedBrief:
    """Plain-language brief and speech script in English or an Indian language."""

    company_code: str
    language_code: str
    language_label: str
    speech_locale: str
    translated_summary: str
    speech_script: str
    educational_disclaimer: str


def localize_retail_brief(
    brief: RetailCompanyBrief,
    language_code: str,
    llm_router: TieredLLMRouter,
) -> LocalizedBrief:
    """Translate a plain-language retail brief using the cheap LLM tier."""
    normalized_lang = language_code.strip().lower()
    if normalized_lang not in SUPPORTED_LANGUAGES:
        normalized_lang = "en"

    language_label, speech_locale = SUPPORTED_LANGUAGES[normalized_lang]
    if normalized_lang == "en":
        speech_script = (
            f"Educational summary for {brief.company_code}. "
            f"{brief.plain_summary} Please note: this is for education and paper trading only."
        )
        return LocalizedBrief(
            company_code=brief.company_code,
            language_code="en",
            language_label=language_label,
            speech_locale=speech_locale,
            translated_summary=brief.plain_summary,
            speech_script=speech_script,
            educational_disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    system_prompt = (
        f"Translate the following Indian retail investor educational summary into {language_label} "
        "in simple, everyday words suitable for a first-time investor. Keep anonymised company codes "
        "(like Company A17) unchanged and preserve the educational-only disclaimer.\n"
        f"{NO_DEANONYMISATION_RULE}"
    )

    def mock_translation() -> str:
        template = LOCAL_TEMPLATES[normalized_lang]
        return (
            f"{template['intro']} {brief.company_code} ({brief.sector}) — "
            f"{brief.plain_summary} {template['risk']}"
        )

    translated_summary = llm_router.complete_text(
        tier="cheap",
        task_name=f"translate_{normalized_lang}_{brief.company_code}",
        system_prompt=system_prompt,
        user_prompt=brief.plain_summary,
        mock_response_fn=mock_translation,
    )
    return LocalizedBrief(
        company_code=brief.company_code,
        language_code=normalized_lang,
        language_label=language_label,
        speech_locale=speech_locale,
        translated_summary=translated_summary,
        speech_script=translated_summary,
        educational_disclaimer=EDUCATIONAL_DISCLAIMER,
    )
