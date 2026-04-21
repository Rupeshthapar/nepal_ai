"""
core/intent_classifier.py
--------------------------
Classifies user queries into intents and sub-intents without loading
a separate ML model (keeping the prototype lightweight for 4 GB VRAM).

Strategy: keyword-signal scoring over multiple weighted rule sets.
Each intent has a set of Nepali + English keywords with weights.
The intent with the highest total signal wins.
Sub-intents are resolved similarly within the winning intent bucket.

Upgrade path: replace `_keyword_score` with a fine-tuned multilingual
classifier when compute resources are available.
"""

import re
from dataclasses import dataclass, field

from core.schemas import (
    ClassifiedIntent,
    FormType,
    HistorySubIntent,
    Intent,
    LegalSubIntent,
)


# ---------------------------------------------------------------------------
# Keyword rule tables
# ---------------------------------------------------------------------------

# Each entry: (regex_pattern, weight)
# Patterns are case-insensitive and Unicode-aware.

_INTENT_RULES: dict[Intent, list[tuple[str, float]]] = {
    Intent.LEGAL_QUERY: [
        # English
        (r"\blaw\b|\blegal\b|\bact\b|\bcode\b|\bstatute\b", 1.5),
        (r"\bconstitution\b|\barticle\b|\bsection\b|\bclause\b", 2.0),
        (r"\bright\b|\bduty\b|\boffence\b|\bpenalty\b|\bpunishment\b", 1.2),
        (r"\bcourt\b|\bjudgment\b|\bverdict\b|\bjudge\b|\blawyer\b", 1.5),
        (r"\bcitizenship\b|\bnationality\b|\bpassport\b", 1.0),
        # Nepali (Devanagari)
        (r"कानून|ऐन|नियम|धारा|अनुच्छेद|संविधान", 2.5),
        (r"अधिकार|कर्तव्य|दण्ड|सजाय|फौजदारी|देवानी", 2.0),
        (r"नागरिकता|राहदानी|अदालत|न्यायाधीश|वकील", 1.8),
    ],
    Intent.HISTORY_QUERY: [
        (r"\bhistory\b|\bhistorical\b|\bpast\b|\bannals\b", 2.0),
        (r"\bking\b|\bwar\b|\bbattle\b|\bdynasty\b|\bempire\b|\btreaty\b", 1.5),
        (r"\bwhen\b.*\b(happen|occur|start|end|found|establish)", 1.2),
        (r"\bwho\b.*\b(king|queen|ruler|prime minister|president)", 1.0),
        (r"\byear\b|\bcentury\b|\bdecade\b|\bbs\b|\bad\b", 0.8),
        (r"इतिहास|ऐतिहासिक|राजा|रानी|युद्ध|सन्धि|राजवंश|शासन", 2.5),
        (r"कहिले|कहाँ|को थिए|कसरी भयो", 1.2),
    ],
    Intent.FORM_ASSIST: [
        (r"\bform\b|\bapply\b|\bapplication\b|\bfill\b|\bfilling\b", 2.0),
        (r"\bpassport\b|\bcitizenship\b|\bdriving licen", 1.8),
        (r"\bvisa\b|\bdocument\b|\bsubmit\b|\brequirement\b", 1.2),
        (r"फारम|आवेदन|भर्न|दरखास्त|कागजात|राहदानी|नागरिकता", 2.5),
    ],
    Intent.POETRY_GENERATION: [
        (r"\bpoem\b|\bpoetry\b|\bverse\b|\blyric\b|\bode\b|\bsonnet\b|\bhaiku\b", 2.5),
        (r"\bwrite.*poem\b|\bcompose\b|\bcreate.*poem\b|\bgenerate.*poem\b", 2.0),
        (r"\brhyme\b|\bstanza\b|\bsong\b|\bliterature\b", 1.2),
        (r"कविता|गजल|गीत|छन्द|पद्य|साहित्य|लेख.*कविता", 2.5),
        (r"लेख्नुहोस्|रचना गर्नुहोस्|कवि", 1.5),
    ],
    Intent.GENERAL_CHAT: [
        (r"\bwhat is\b|\btell me\b|\bexplain\b|\bdescribe\b", 0.5),
        (r"\bnepal\b|\bnepali\b|\bkathmandu\b|\bculture\b|\btradition\b", 0.8),
        (r"\bfestival\b|\breligion\b|\bgeography\b|\beconomy\b", 0.8),
        (r"नेपाल|काठमाण्डौ|संस्कृति|धर्म|भूगोल|अर्थतन्त्र|चाड", 1.0),
    ],
}

_LEGAL_SUB_RULES: dict[LegalSubIntent, list[tuple[str, float]]] = {
    LegalSubIntent.CONSTITUTION: [
        (r"constitution|संविधान|fundamental right|मौलिक हक|article \d+|धारा \d+", 2.0),
    ],
    LegalSubIntent.CITIZENSHIP: [
        (r"citizenship|नागरिकता|naturali|foreigner", 2.0),
    ],
    LegalSubIntent.CRIMINAL: [
        (r"criminal|फौजदारी|crime|अपराध|murder|theft|rape|चोरी|हत्या", 2.0),
    ],
    LegalSubIntent.CIVIL: [
        (r"civil|देवानी|property|सम्पत्ति|contract|marriage|divorce|बिवाह", 2.0),
    ],
    LegalSubIntent.ADMINISTRATIVE: [
        (r"administrative|प्रशासनिक|government|सरकार|ministry|मन्त्रालय", 1.5),
    ],
}

_HISTORY_SUB_RULES: dict[HistorySubIntent, list[tuple[str, float]]] = {
    HistorySubIntent.EVENT: [
        (r"event|घटना|incident|uprising|revolution|movement|आन्दोलन", 2.0),
    ],
    HistorySubIntent.TIMELINE: [
        (r"timeline|chronolog|when|कहिले|सन्|date|year|century", 1.8),
    ],
    HistorySubIntent.PERSONALITY: [
        (r"who|who is|who was|ko|king|queen|prime minister|राजा|रानी|प्रधानमन्त्री|leader|नेता|shah|rana|thapa|koirala|narayan|prithvi|tribhuvan|birendra|prachanda|jung bahadur", 2.5),
    ],
    HistorySubIntent.TREATY: [
        (r"treaty|सन्धि|agreement|सम्झौता|pact|accord", 2.0),
    ],
}

# Date extraction — simple BS/AD patterns
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}\s*(?:bs|बि\.?सं\.?|bikram)\b", re.IGNORECASE),
    re.compile(r"\b\d{4}\s*(?:ad|ce|सन्)\b", re.IGNORECASE),
    re.compile(r"\bbs\s*\d{4}\b", re.IGNORECASE),
    re.compile(r"(?:सन्|ईस्वी)\s*\d{4}"),
]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def _keyword_score(text: str, rules: list[tuple[str, float]]) -> float:
    """Sum weights of all matching patterns in *rules* against *text*."""
    score = 0.0
    for pattern, weight in rules:
        if re.search(pattern, text, flags=re.IGNORECASE | re.UNICODE):
            score += weight
    return score


def _classify_sub_intent(
    query: str, intent: Intent
) -> str | None:
    """Return the best-matching sub-intent label for the given intent."""
    if intent == Intent.LEGAL_QUERY:
        best = max(
            _LEGAL_SUB_RULES.items(),
            key=lambda kv: _keyword_score(query, kv[1]),
        )
        return best[0].value if _keyword_score(query, best[1]) > 0 else LegalSubIntent.OTHER.value
    if intent == Intent.HISTORY_QUERY:
        best = max(
            _HISTORY_SUB_RULES.items(),
            key=lambda kv: _keyword_score(query, kv[1]),
        )
        return best[0].value if _keyword_score(query, best[1]) > 0 else HistorySubIntent.OTHER.value
    if intent == Intent.FORM_ASSIST:
        for form_type in FormType:
            if re.search(form_type.value.replace("_", "[ _]?"), query, re.IGNORECASE):
                return form_type.value
        return FormType.OTHER.value
    return None


def _extract_dates(query: str) -> list[str]:
    """Extract raw BS/AD date strings from the query."""
    dates: list[str] = []
    for pattern in _DATE_PATTERNS:
        dates.extend(pattern.findall(query))
    return list(set(dates))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_intent(query: str) -> ClassifiedIntent:
    """
    Classify *query* into an intent + sub-intent.

    Returns a ClassifiedIntent with confidence in [0, 1].
    Confidence is derived from how dominant the winning intent score is
    relative to the sum of all scores.
    """
    scores: dict[Intent, float] = {
        intent: _keyword_score(query, rules)
        for intent, rules in _INTENT_RULES.items()
    }

    total = sum(scores.values())

    if total == 0:
        # No signals at all → fall back to general chat with low confidence
        return ClassifiedIntent(
            intent=Intent.GENERAL_CHAT,
            sub_intent=None,
            confidence=0.40,
            extracted_dates=[],
        )

    best_intent = max(scores, key=scores.__getitem__)
    confidence = round(scores[best_intent] / total, 3)

    # Enforce minimum spread — if top score is tiny, lower confidence
    if scores[best_intent] < 1.0:
        confidence = min(confidence, 0.55)

    sub_intent = _classify_sub_intent(query, best_intent)
    extracted_dates = _extract_dates(query)

    return ClassifiedIntent(
        intent=best_intent,
        sub_intent=sub_intent,
        confidence=confidence,
        extracted_dates=extracted_dates,
    )
