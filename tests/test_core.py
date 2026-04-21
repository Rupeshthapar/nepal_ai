"""
tests/test_core.py
------------------
Unit tests for language detection, intent classification, and date conversion.
These tests run entirely on CPU without requiring Ollama or FAISS indexes.

Run with:
  pytest tests/test_core.py -v
"""

import pytest
from core.language_detector import detect_language
from core.intent_classifier import classify_intent
from core.date_converter import bs_to_ad, ad_to_bs, convert_dates_in_query
from core.schemas import Intent, Language


# ---------------------------------------------------------------------------
# Language detection tests
# ---------------------------------------------------------------------------

class TestLanguageDetection:

    def test_nepali_devanagari(self):
        result = detect_language("नेपालको संविधान के हो?")
        assert result.language == Language.NEPALI
        assert result.confidence > 0.80

    def test_english_query(self):
        result = detect_language("What is the Constitution of Nepal?")
        assert result.language == Language.ENGLISH
        assert result.confidence > 0.60

    def test_mixed_query(self):
        result = detect_language("Nepal को संविधान article 17 के भन्छ?")
        # Should be detected as MIXED or NEPALI — not pure English
        assert result.language in (Language.MIXED, Language.NEPALI)

    def test_romanized_detection(self):
        result = detect_language("nepali ma kanoon ke ho tapai batau")
        assert result.language == Language.ROMANIZED

    def test_normalised_query_unchanged_for_devanagari(self):
        q = "धारा १७ बारे बताउनुहोस्"
        result = detect_language(q)
        assert result.normalised_query == q


# ---------------------------------------------------------------------------
# Intent classification tests
# ---------------------------------------------------------------------------

class TestIntentClassification:

    def test_legal_english(self):
        result = classify_intent("What does article 17 of the Nepal constitution say?")
        assert result.intent == Intent.LEGAL_QUERY

    def test_legal_nepali(self):
        result = classify_intent("नेपालको संविधानमा मौलिक हकहरू के के छन्?")
        assert result.intent == Intent.LEGAL_QUERY

    def test_history_english(self):
        result = classify_intent("When did the Rana oligarchy begin in Nepal?")
        assert result.intent == Intent.HISTORY_QUERY

    def test_history_nepali(self):
        result = classify_intent("पृथ्वीनारायण शाहले नेपाल कहिले एकीकरण गर्नुभयो?")
        assert result.intent == Intent.HISTORY_QUERY

    def test_form_english(self):
        result = classify_intent("How do I fill out the passport application form?")
        assert result.intent == Intent.FORM_ASSIST

    def test_poetry_english(self):
        result = classify_intent("Write a poem about the Himalayan mountains in Nepali")
        assert result.intent == Intent.POETRY_GENERATION

    def test_poetry_nepali(self):
        result = classify_intent("हिमालको बारेमा एउटा कविता लेखिदिनुहोस्")
        assert result.intent == Intent.POETRY_GENERATION

    def test_general_chat(self):
        result = classify_intent("Tell me about Nepal's culture and festivals")
        assert result.intent == Intent.GENERAL_CHAT

    def test_confidence_range(self):
        result = classify_intent("What are Nepal's fundamental rights?")
        assert 0.0 <= result.confidence <= 1.0

    def test_legal_sub_intent_constitution(self):
        result = classify_intent("What does article 18 about equality say?")
        assert result.intent == Intent.LEGAL_QUERY
        assert result.sub_intent == "constitution"

    def test_date_extraction(self):
        result = classify_intent("What happened in Nepal in 2007 BS?")
        assert len(result.extracted_dates) > 0


# ---------------------------------------------------------------------------
# Date conversion tests
# ---------------------------------------------------------------------------

class TestDateConversion:

    def test_bs_to_ad_known_year(self):
        result = bs_to_ad(2072, 1, 12)  # 2015-04-25 (earthquake date)
        assert result.ad is not None
        assert "2015" in result.ad

    def test_bs_to_ad_epoch(self):
        result = bs_to_ad(2000, 1, 1)
        assert "1943" in result.ad

    def test_bs_to_ad_confidence_exact(self):
        result = bs_to_ad(2080)
        assert result.confidence.value == "exact"

    def test_bs_to_ad_outside_table(self):
        result = bs_to_ad(1850)  # before lookup table
        assert result.confidence.value == "approximate"

    def test_ad_to_bs(self):
        result = ad_to_bs(2008)  # year republic declared
        assert result.bs is not None
        assert "2065" in result.bs or "2064" in result.bs  # ±1 year

    def test_convert_dates_in_query(self):
        dates = convert_dates_in_query(["2007 BS", "1951 AD"])
        assert len(dates) == 2

    def test_bs_field_present(self):
        result = bs_to_ad(2079)
        assert "2079" in result.bs

    def test_input_date_field(self):
        result = bs_to_ad(2075, 6, 15)
        assert "2075" in result.input_date


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestSchemas:

    def test_query_request_valid(self):
        from core.schemas import QueryRequest
        req = QueryRequest(query="Tell me about Nepal")
        assert req.query == "Tell me about Nepal"

    def test_query_request_empty_raises(self):
        from core.schemas import QueryRequest
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            QueryRequest(query="")

    def test_nepal_ai_response_structure(self):
        from core.schemas import NepalAIResponse, Intent
        resp = NepalAIResponse(
            answer_np="नेपाल एक सुन्दर देश हो।",
            answer_en="Nepal is a beautiful country.",
            intent=Intent.GENERAL_CHAT,
            confidence=0.85,
        )
        assert resp.needs_clarification == False
        assert resp.sources == []
        assert resp.follow_up_suggestions_np == []
