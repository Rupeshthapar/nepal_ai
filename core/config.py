"""
core/config.py
--------------
Centralised settings loaded from .env (or environment variables).
All other modules import from here — never read os.environ directly.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    """Application-wide settings with sensible defaults for development."""

    # --- Ollama / LLM ---
    ollama_base_url: str = Field("http://localhost:11434", env="OLLAMA_BASE_URL")
    ollama_model: str = Field("llama3.2:3b", env="OLLAMA_MODEL")
    ollama_timeout: int = Field(120, env="OLLAMA_TIMEOUT")

    # --- Embeddings ---
    embedding_model: str = Field(
        "paraphrase-multilingual-MiniLM-L12-v2", env="EMBEDDING_MODEL"
    )
    embedding_device: str = Field("cpu", env="EMBEDDING_DEVICE")

    # --- RAG retrieval ---
    top_k_results: int = Field(5, env="TOP_K_RESULTS")
    min_similarity_score: float = Field(0.35, env="MIN_SIMILARITY_SCORE")
    max_context_tokens: int = Field(1800, env="MAX_CONTEXT_TOKENS")

    # --- API ---
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    api_debug: bool = Field(True, env="API_DEBUG")
    api_title: str = Field("Nepal AI Assistant", env="API_TITLE")
    api_version: str = Field("0.1.0", env="API_VERSION")

    # --- Paths ---
    data_dir: Path = Field(Path("./data"), env="DATA_DIR")
    index_dir: Path = Field(Path("./rag/knowledge_bases"), env="INDEX_DIR")
    log_level: str = Field("INFO", env="LOG_LEVEL")

    # --- Response quality ---
    confidence_threshold: float = Field(0.60, env="CONFIDENCE_THRESHOLD")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
