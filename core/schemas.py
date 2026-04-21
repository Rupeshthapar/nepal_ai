"""
core/schemas.py
---------------
Pydantic models shared across all API routes and internal modules.
Every response from the system follows the NepalAIResponse structure —
bilingual, source-cited, with follow-up suggestions in both languages.
"""

from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Language(str, Enum):
    NEPALI = "nepali"
    ENGLISH = "english"
    MIXED = "mixed"
    ROMANIZED = "romanized"  # will be normalised before processing


class Intent(str, Enum):
    LEGAL_QUERY = "legal_query"
    HISTORY_QUERY = "history_query"
    FORM_ASSIST = "form_assist"
    POETRY_GENERATION = "poetry_generation"
    GENERAL_CHAT = "general_chat"


class LegalSubIntent(str, Enum):
    CONSTITUTION = "constitution"
    CITIZENSHIP = "citizenship"
    CRIMINAL = "criminal"
    CIVIL = "civil"
    ADMINISTRATIVE = "administrative"
    OTHER = "other"


class HistorySubIntent(str, Enum):
    EVENT = "event"
    TIMELINE = "timeline"
    PERSONALITY = "personality"
    TREATY = "treaty"
    OTHER = "other"


class FormType(str, Enum):
    PASSPORT = "passport"
    CITIZENSHIP = "citizenship"
    DRIVING_LICENSE = "driving_license"
    VOTER_ID = "voter_id"
    OTHER = "other"


class DateConfidence(str, Enum):
    EXACT = "exact"
    APPROXIMATE = "approximate"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    """Single user query — the only input schema for /api/v1/query."""

    query: str = Field(..., min_length=1, max_length=4000, description="User's question")
    response_language: Language | None = Field(
        None,
        description="Force a response language. If None, auto-detected and mixed as needed.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "नेपालको संविधानमा मौलिक हकहरू के के छन्?",
                "response_language": None,
            }
        }


# ---------------------------------------------------------------------------
# Internal pipeline schemas (not exposed in API docs directly)
# ---------------------------------------------------------------------------


class DetectedLanguage(BaseModel):
    """Output of the language detector."""

    language: Language
    confidence: float = Field(..., ge=0.0, le=1.0)
    normalised_query: str  # Romanized → Devanagari if applicable; else unchanged


class ClassifiedIntent(BaseModel):
    """Output of the intent classifier."""

    intent: Intent
    sub_intent: str | None = None  # one of the sub-intent enums, serialised as str
    confidence: float = Field(..., ge=0.0, le=1.0)
    extracted_dates: list[str] = Field(default_factory=list)  # raw date strings found


class ConvertedDate(BaseModel):
    """Output of the BS ↔ AD date converter."""

    input_date: str
    bs: str | None = None
    ad: str | None = None
    confidence: DateConfidence = DateConfidence.UNKNOWN
    notes: str = ""


class RetrievedChunk(BaseModel):
    """A single knowledge-base document chunk returned by RAG."""

    chunk_id: str
    source_id: str
    title: str
    content: str
    content_np: str | None = None  # Nepali version if bilingual doc
    category: str
    source_name: str
    effective_date: str | None = None
    version: str | None = None
    similarity_score: float


class LawMetadata(BaseModel):
    """Version-aware law metadata attached to legal chunks."""

    law_name: str
    version: str
    effective_date: str
    amendment_history: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------


class NepalAIResponse(BaseModel):
    """
    The canonical response shape for every endpoint.
    Always bilingual, always sourced, always structured.
    """

    answer_np: str = Field(..., description="Answer in Nepali (Devanagari)")
    answer_en: str = Field(..., description="Answer in English")
    intent: Intent
    sub_intent: str | None = None
    sources: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of {title, source_name, effective_date, url?} dicts",
    )
    follow_up_suggestions_np: list[str] = Field(default_factory=list)
    follow_up_suggestions_en: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_clarification: bool = Field(
        False,
        description="True when confidence < threshold; answer fields contain clarification prompts",
    )
    date_conversions: list[ConvertedDate] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "answer_np": "नेपालको संविधान २०७२ अनुसार...",
                "answer_en": "According to the Constitution of Nepal 2015...",
                "intent": "legal_query",
                "sub_intent": "constitution",
                "sources": [
                    {
                        "title": "Constitution of Nepal 2015 — Article 16",
                        "source_name": "Nepal Law Commission",
                        "effective_date": "2015-09-20",
                    }
                ],
                "follow_up_suggestions_np": ["धारा १७ बारे थप जान्न चाहनुहुन्छ?"],
                "follow_up_suggestions_en": ["Would you like to know more about Article 17?"],
                "confidence": 0.87,
                "needs_clarification": False,
                "date_conversions": [],
            }
        }
