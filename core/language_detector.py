"""
core/language_detector.py
Detects language and whether the user wants a response in English.
Default response language is always Nepali.
English response is triggered only when user explicitly requests it.
"""

import re
import unicodedata
from functools import lru_cache

from loguru import logger
from core.schemas import DetectedLanguage, Language

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_ROMANIZED_NEPALI_HINTS: frozenset = frozenset({
    "ma", "timi", "tapai", "ke", "kasari", "kina", "kahile",
    "kaha", "ko", "cha", "chha", "chaina", "ho", "haina", "huncha",
    "nepali", "nepal", "desh", "kanoon", "samvidhan", "sarkar",
    "adhikar", "rastriya", "pradesh", "jilla",
})

# Phrases that explicitly request English output
_ENGLISH_REQUEST_PATTERNS = re.compile(
    r"\b(in english|give.*english|answer.*english|respond.*english|"
    r"english only|reply.*english|english answer|tell.*english)\b",
    re.IGNORECASE
)

_DEVANAGARI_THRESHOLD = 0.15


def _devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    deva_count = len(_DEVANAGARI_RE.findall(text))
    non_ws = sum(1 for c in text if not c.isspace())
    return deva_count / non_ws if non_ws else 0.0


def _has_romanized_hints(text: str) -> bool:
    tokens = set(re.split(r"\W+", text.lower()))
    return len(tokens & _ROMANIZED_NEPALI_HINTS) >= 2


def _normalise_romanized(text: str) -> str:
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        return transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
    except Exception:
        return text


def _langdetect_language(text: str) -> tuple:
    try:
        from langdetect import detect_langs
        results = detect_langs(text)
        if results:
            top = results[0]
            return top.lang, top.prob
    except Exception:
        pass
    return "en", 0.5


def wants_english_response(query: str) -> bool:
    """Return True if the user explicitly asked for an English response."""
    return bool(_ENGLISH_REQUEST_PATTERNS.search(query))


def strip_language_modifier(query: str) -> str:
    """Remove 'in english', 'in nepali' etc. before intent classification."""
    import re
    cleaned = re.sub(
        r"\s*(in english|in nepali|answer in english|reply in english|"
        r"give.*english|tell.*english|english only|english please)\s*",
        " ", query, flags=re.IGNORECASE
    ).strip().rstrip("?").strip() + ("?" if query.strip().endswith("?") else "")
    return cleaned


def detect_language(query: str) -> DetectedLanguage:
    stripped = query.strip()
    deva_ratio = _devanagari_ratio(stripped)

    if deva_ratio >= _DEVANAGARI_THRESHOLD:
        latin_ratio = 1.0 - deva_ratio
        language = Language.MIXED if latin_ratio > 0.25 else Language.NEPALI
        return DetectedLanguage(
            language=language,
            confidence=round(0.9 + deva_ratio * 0.1, 3),
            normalised_query=stripped,
        )

    if _has_romanized_hints(stripped):
        normalised = _normalise_romanized(stripped)
        return DetectedLanguage(
            language=Language.ROMANIZED,
            confidence=0.72,
            normalised_query=normalised,
        )

    lang_code, prob = _langdetect_language(stripped)
    if lang_code in ("ne", "hi"):
        return DetectedLanguage(
            language=Language.NEPALI,
            confidence=round(prob * 0.85, 3),
            normalised_query=stripped,
        )

    return DetectedLanguage(
        language=Language.ENGLISH,
        confidence=round(prob, 3),
        normalised_query=stripped,
    )
