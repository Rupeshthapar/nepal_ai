"""
api/routes/chat.py
------------------
The primary query endpoint.  All user interactions go through POST /api/v1/query.
"""

from fastapi import APIRouter, HTTPException
from loguru import logger

from core.orchestrator import process_query
from core.schemas import NepalAIResponse, QueryRequest

router = APIRouter()


@router.post(
    "/query",
    response_model=NepalAIResponse,
    summary="Ask Nepal AI",
    description=(
        "Send a question in Nepali, English, or mixed. "
        "Returns a bilingual structured answer with sources and follow-up suggestions."
    ),
)
async def query(request: QueryRequest) -> NepalAIResponse:
    """
    Main entry point for all user queries.

    - Detects language automatically
    - Classifies intent (legal, history, form, poetry, general)
    - Retrieves relevant documents via RAG
    - Generates a bilingual answer via the local LLM
    - Returns structured JSON with sources and follow-up suggestions
    """
    try:
        logger.info(f"Query received: '{request.query[:80]}...'")
        response = await process_query(request)
        logger.info(f"Response intent={response.intent} confidence={response.confidence}")
        return response
    except RuntimeError as exc:
        # Ollama not running or similar infrastructure error
        logger.error(f"Runtime error: {exc}")
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Unhandled error processing query: {exc}")
        raise HTTPException(status_code=500, detail="Internal server error. Check logs.")


@router.post(
    "/date/convert",
    summary="BS ↔ AD date conversion",
    description="Convert a Bikram Sambat year to Gregorian or vice versa.",
)
async def convert_date(year: int, calendar: str = "BS"):
    """
    Standalone BS ↔ AD conversion endpoint.

    Args:
        year:     The year to convert (e.g. 2080 for BS, 2023 for AD).
        calendar: 'BS' or 'AD'
    """
    from core.date_converter import ad_to_bs, bs_to_ad

    calendar = calendar.upper()
    if calendar == "BS":
        return bs_to_ad(year)
    elif calendar == "AD":
        return ad_to_bs(year)
    else:
        raise HTTPException(status_code=400, detail="calendar must be 'BS' or 'AD'")
