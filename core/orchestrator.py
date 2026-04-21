"""
core/orchestrator.py
Full pipeline. Stateless — no memory.
Default output: Nepali.
English output: only when user explicitly requests it.
"""

from __future__ import annotations
from loguru import logger

from core.config import get_settings
from core.date_converter import convert_dates_in_query
from core.intent_classifier import classify_intent
from core.language_detector import detect_language, wants_english_response, strip_language_modifier
from core.unicode_normaliser import normalise
from core.unicode_normaliser import normalise
from core.response_formatter import format_response
from core.schemas import Intent, NepalAIResponse, QueryRequest
from llm.client import get_llm_client
from llm.prompts.templates import (
    NEPAL_AI_PERSONA_NEPALI,
    NEPAL_AI_PERSONA_ENGLISH,
    build_clarification_prompt,
    build_form_prompt,
    build_general_prompt,
    build_history_prompt,
    build_legal_prompt,
    build_poetry_prompt,
)
from rag.retriever import get_retriever

_FORM_SCHEMAS = {
    "passport": {
        "Full Name (Nepali)": "पूरा नाम देवनागरीमा",
        "Full Name (English)": "Romanized full name",
        "Date of Birth (AD)": "YYYY-MM-DD",
        "Place of Birth": "District/Municipality",
        "Citizenship Number": "नागरिकता प्रमाणपत्र नम्बर",
        "Father's Name": "बुबाको नाम",
        "Mother's Name": "आमाको नाम",
        "Permanent Address": "जिल्ला, गाउँपालिका/नगरपालिका, वडा नम्बर",
        "Phone Number": "सम्पर्क नम्बर",
    },
    "citizenship": {
        "Applicant Name": "आवेदकको नाम",
        "Date of Birth (BS)": "जन्म मिति बि.सं.",
        "Place of Birth": "जन्म स्थान",
        "Father Citizenship No": "बुबाको नागरिकता नम्बर",
        "Permanent Address": "स्थायी ठेगाना",
        "Phone Number": "फोन नम्बर",
    },
    "driving_license": {
        "Full Name": "पूरा नाम",
        "Date of Birth": "जन्म मिति",
        "Blood Group": "रक्त समूह",
        "License Category": "श्रेणी (A/B/C)",
        "Citizenship Number": "नागरिकता नम्बर",
        "Permanent Address": "स्थायी ठेगाना",
    },
    "voter_id": {
        "Full Name": "पूरा नाम",
        "Date of Birth": "जन्म मिति",
        "Citizenship Number": "नागरिकता नम्बर",
        "Ward Number": "वडा नम्बर",
        "Permanent Address": "मतदान क्षेत्र सहित ठेगाना",
    },
}


async def process_query(request: QueryRequest) -> NepalAIResponse:
    cfg = get_settings()
    llm = get_llm_client()
    retriever = get_retriever()

    # 1. Detect language + check if English response requested
    normalised_input = normalise(request.query)
    lang_result = detect_language(normalised_input)
    english_mode = wants_english_response(normalised_input)
    query = lang_result.normalised_query

    logger.info(f"Language: {lang_result.language} | English mode: {english_mode}")

    # 2. Pick system persona based on requested output language
    persona = NEPAL_AI_PERSONA_ENGLISH if english_mode else NEPAL_AI_PERSONA_NEPALI

    # 3. Intent classification
    # Strip 'in english' suffix before classification so intent is not confused
    clean_query = strip_language_modifier(query)
    intent_result = classify_intent(clean_query)
    logger.info(f"Intent: {intent_result.intent} / {intent_result.sub_intent} (conf={intent_result.confidence})")

    # 4. Date conversion
    date_conversions = []
    if intent_result.extracted_dates:
        date_conversions = convert_dates_in_query(intent_result.extracted_dates)
        for dc in date_conversions:
            if dc.ad:
                query = f"{query} ({dc.bs} = {dc.ad})"

    # 5. Low confidence → clarify
    if intent_result.confidence < cfg.confidence_threshold:
        prompt = build_clarification_prompt(query, intent_result.intent.value)
        raw = await llm.generate(prompt=prompt, system=persona, temperature=0.3)
        return format_response(raw, intent_result, [], date_conversions, english_mode)

    # 6. Route to domain
    retrieved_chunks = []
    intent = intent_result.intent
    sub_intent = intent_result.sub_intent

    if intent == Intent.LEGAL_QUERY:
        retrieved_chunks = retriever.retrieve("legal", query)
        prompt = build_legal_prompt(query, [c.content for c in retrieved_chunks], sub_intent)
        temperature = 0.2

    elif intent == Intent.HISTORY_QUERY:
        retrieved_chunks = retriever.retrieve("history", query)
        prompt = build_history_prompt(query, [c.content for c in retrieved_chunks], sub_intent)
        temperature = 0.3

    elif intent == Intent.FORM_ASSIST:
        schema = _FORM_SCHEMAS.get(sub_intent or "passport", _FORM_SCHEMAS["passport"])
        prompt = build_form_prompt(query, sub_intent or "passport", schema)
        temperature = 0.3

    elif intent == Intent.POETRY_GENERATION:
        retrieved_chunks = retriever.retrieve("cultural", query, top_k=2)
        style = retrieved_chunks[0].content if retrieved_chunks else ""
        prompt = build_poetry_prompt(query, style)
        temperature = 0.8

    else:
        retrieved_chunks = retriever.retrieve_multi(["legal", "history", "cultural"], query, top_k=4)
        prompt = build_general_prompt(query, [c.content for c in retrieved_chunks])
        temperature = 0.5

    # 7. Generate
    raw = await llm.generate(prompt=prompt, system=persona, temperature=temperature)
    logger.debug(f"LLM output ({len(raw)} chars)")

    # 8. Format and return
    return format_response(raw, intent_result, retrieved_chunks, date_conversions, english_mode)
