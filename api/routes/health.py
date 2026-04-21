"""
api/routes/health.py
--------------------
Health check endpoints — used by load balancers and monitoring.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from core.config import get_settings
from llm.client import get_llm_client

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str
    ollama_reachable: bool
    model: str


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health() -> HealthResponse:
    """Returns service health and Ollama connectivity status."""
    cfg = get_settings()
    llm = get_llm_client()
    ollama_ok = await llm.health_check()
    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        version=cfg.api_version,
        ollama_reachable=ollama_ok,
        model=cfg.ollama_model,
    )
