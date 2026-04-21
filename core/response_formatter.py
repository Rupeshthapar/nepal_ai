"""
core/response_formatter.py
Parses LLM output into NepalAIResponse.
Handles both Nepali-only and English-only response modes.
"""

from __future__ import annotations
import re
from typing import Any

from loguru import logger
from core.config import get_settings
from core.schemas import ClassifiedIntent, ConvertedDate, Intent, NepalAIResponse, RetrievedChunk

_FALLBACK_NP = "माफ गर्नुहोस्, उत्तर फर्म्याट गर्न सकिएन। कृपया पुनः प्रयास गर्नुहोस्।"
_FALLBACK_EN = "Sorry, the response could not be formatted. Please try again."

_SEC = {
    "nepali":  re.compile(r"---NEPALI---\s*(.*?)(?=---ENGLISH---|---SOURCES---|---FOLLOWUP---|$)", re.DOTALL),
    "english": re.compile(r"---ENGLISH---\s*(.*?)(?=---NEPALI---|---SOURCES---|---FOLLOWUP---|$)", re.DOTALL),
    "sources": re.compile(r"---SOURCES---\s*(.*?)(?=---NEPALI---|---ENGLISH---|---FOLLOWUP---|$)", re.DOTALL),
    "followup":re.compile(r"---FOLLOWUP---\s*(.*?)$", re.DOTALL),
}


def _get(text: str, key: str) -> str:
    m = _SEC[key].search(text)
    if m:
        return m.group(1).strip()
    # Fallback: if no delimiter found and key is nepali/english, return full text
    if key in ("nepali", "english"):
        # Strip any other delimiters that may exist
        clean = text
        for delim in ["---NEPALI---", "---ENGLISH---", "---SOURCES---", "---FOLLOWUP---"]:
            clean = clean.replace(delim, "")
        return clean.strip()
    return ""


def _parse_sources(raw: str, chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    # Always build sources directly from retrieved chunks — ignore LLM source text
    # This avoids garbage when the model formats sources differently
    seen = set()
    sources = []
    for chunk in chunks:
        if chunk.title not in seen and chunk.similarity_score >= 0.35:
            seen.add(chunk.title)
            sources.append({
                "title": chunk.title,
                "source_name": chunk.source_name,
                "effective_date": chunk.effective_date,
                "version": chunk.version,
                "category": chunk.category,
            })
    return sources


def _is_likely_hindi(text: str) -> bool:
    """Detect Hindi markers — क्या, हैं, करें, हो, में, के लिए etc."""
    import re
    hindi_markers = re.compile(
        r"(क्या|हैं|करें|कीजिए|बताइए|बताएं|संविधानात्मक|प्रक्रियाएँ|अधिकारों|करने वाली)"
    )
    return bool(hindi_markers.search(text))


def _parse_followups(raw: str) -> tuple[list[str], list[str]]:
    np_s, en_s = [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        np_m = re.search(r"NP:\s*(.+?)(?:\s*\|\s*EN:|$)", line)
        en_m = re.search(r"EN:\s*(.+?)$", line)
        if np_m:
            val = np_m.group(1).strip()
            if not _is_likely_hindi(val):
                np_s.append(val)
        if en_m:
            en_s.append(en_m.group(1).strip())
    return np_s[:3], en_s[:3]


def format_response(
    raw: str,
    intent_result: ClassifiedIntent,
    chunks: list[RetrievedChunk],
    date_conversions: list[ConvertedDate],
    english_mode: bool = False,
) -> NepalAIResponse:
    cfg = get_settings()

    if english_mode:
        # English-only mode: extract ---ENGLISH--- section
        answer_en = _get(raw, "english")
        if not answer_en:
            # fallback: if model didn't use delimiter, use raw output
            answer_en = raw.strip() or _FALLBACK_EN
        answer_np = "यो उत्तर अंग्रेजीमा अनुरोध गरिएको थियो।"
    else:
        # Default Nepali mode
        answer_np = _get(raw, "nepali")
        if not answer_np:
            answer_np = raw.strip() or _FALLBACK_NP
        answer_en = "English response not requested. Ask 'in english' to get an English answer."

    raw_sources  = _get(raw, "sources")
    raw_followup = _get(raw, "followup")
    sources = _parse_sources(raw_sources, chunks)
    followup_np, followup_en = _parse_followups(raw_followup)

    return NepalAIResponse(
        answer_np=answer_np,
        answer_en=answer_en,
        intent=intent_result.intent,
        sub_intent=intent_result.sub_intent,
        sources=sources,
        follow_up_suggestions_np=followup_np,
        follow_up_suggestions_en=followup_en,
        confidence=intent_result.confidence,
        needs_clarification=intent_result.confidence < cfg.confidence_threshold,
        date_conversions=date_conversions,
    )
