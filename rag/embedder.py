"""
rag/embedder.py
---------------
Wraps sentence-transformers to produce multilingual embeddings that
work for both Nepali (Devanagari) and English text.

Model: paraphrase-multilingual-MiniLM-L12-v2
  - 118 M parameters, ~420 MB on disk
  - Supports 50+ languages including Nepali
  - Runs comfortably on CPU
  - Output dimension: 384

The Embedder is a singleton loaded once at startup via get_embedder().
"""

from __future__ import annotations

import numpy as np
from functools import lru_cache
from typing import Union

from loguru import logger
from sentence_transformers import SentenceTransformer

from core.config import get_settings


class Embedder:
    """
    Thin wrapper around SentenceTransformer.
    All methods return float32 numpy arrays.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        logger.info(f"Loading embedding model '{model_name}' on {device} ...")
        self._model = SentenceTransformer(model_name, device=device)
        self._dim: int = self._model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model ready. Dimension: {self._dim}")

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        return self._dim

    def embed(self, texts: Union[str, list[str]]) -> np.ndarray:
        """
        Embed one or more texts.

        Args:
            texts: A single string or a list of strings.

        Returns:
            np.ndarray of shape (n_texts, dimension) with dtype float32.
        """
        if isinstance(texts, str):
            texts = [texts]
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine similarity via dot product
            show_progress_bar=False,
            batch_size=32,
        )
        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.

        Returns:
            np.ndarray of shape (1, dimension).
        """
        return self.embed([query])


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """
    Return a cached singleton Embedder.
    Called once at startup; subsequent calls return the cached instance.
    """
    cfg = get_settings()
    return Embedder(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
    )
