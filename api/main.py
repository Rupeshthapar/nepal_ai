"""
api/main.py
-----------
FastAPI application factory.  Registers all routers and startup events.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.routes import chat, health
from core.config import get_settings
from rag.embedder import get_embedder
from rag.retriever import get_retriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan: pre-warm the embedding model and index loader
    so the first real request doesn't pay the cold-start cost.
    """
    cfg = get_settings()
    logger.info(f"Starting {cfg.api_title} v{cfg.api_version}")
    logger.info("Pre-warming embedding model...")
    get_embedder()              # downloads + caches on first run
    logger.info("Pre-loading RAG indexes...")
    retriever = get_retriever()
    for domain in ("legal", "history", "cultural"):
        retriever._load_index(domain)   # warm cache; warns if index missing
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down Nepal AI.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = get_settings()

    app = FastAPI(
        title=cfg.api_title,
        version=cfg.api_version,
        description=(
            "Nepal-centric AI assistant — legal Q&A, history, form assistance, "
            "and Nepali literature. Bilingual (Nepali + English)."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — allow all origins in development; restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])
    app.include_router(chat.router, prefix="/api/v1", tags=["Query"])

    return app


# Expose app for `uvicorn api.main:app`
app = create_app()
