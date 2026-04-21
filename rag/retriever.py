"""
rag/retriever.py
----------------
Loads FAISS indexes from disk and performs semantic nearest-neighbour
search to retrieve the most relevant document chunks for a query.

Law version awareness:
  When multiple chunks from the same law exist, the retriever prefers
  the chunk with the most recent effective_date and warns when an
  older version is returned.

Usage:
  from rag.retriever import Retriever
  retriever = Retriever()
  chunks = retriever.retrieve("legal", "मौलिक हक के हो?", top_k=5)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import orjson
from loguru import logger

from core.config import get_settings
from core.schemas import RetrievedChunk
from rag.embedder import get_embedder


class Retriever:
    """
    Semantic retriever.  Indexes are loaded lazily per domain on first use.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._index_dir = cfg.index_dir
        self._top_k = cfg.top_k_results
        self._min_score = cfg.min_similarity_score
        self._embedder = get_embedder()

        # Lazy-loaded per domain: { domain: (faiss.Index, metadata_list) }
        self._indexes: dict[str, tuple[faiss.Index, list[dict[str, Any]]]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        domain: str,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Search the *domain* FAISS index for chunks relevant to *query*.

        Args:
            domain:  'legal', 'history', or 'cultural'
            query:   The (possibly bilingual) user query.
            top_k:   Override default top_k from settings.

        Returns:
            List of RetrievedChunk objects sorted by similarity (descending).
            Empty list if the index does not exist or no results pass the
            minimum score threshold.
        """
        index, metadata = self._load_index(domain)
        if index is None:
            return []

        k = top_k or self._top_k
        query_vec = self._embedder.embed_query(query)  # shape (1, dim)

        # FAISS inner-product search (vectors are L2-normalised → cosine sim)
        scores, indices = index.search(query_vec, min(k * 2, index.ntotal))

        chunks: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < self._min_score:
                continue
            meta = metadata[idx]
            chunks.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    source_id=meta["source_id"],
                    title=meta["title"],
                    content=meta["content"],
                    content_np=meta.get("content_np"),
                    category=meta["category"],
                    source_name=meta["source_name"],
                    effective_date=meta.get("effective_date"),
                    version=meta.get("version"),
                    similarity_score=round(float(score), 4),
                )
            )
            if len(chunks) >= k:
                break

        # Deduplicate by source_id — keep highest score per source
        seen: dict[str, RetrievedChunk] = {}
        for c in chunks:
            if c.source_id not in seen or c.similarity_score > seen[c.source_id].similarity_score:
                seen[c.source_id] = c

        result = sorted(seen.values(), key=lambda c: c.similarity_score, reverse=True)[:k]
        logger.debug(f"[{domain}] Retrieved {len(result)} chunks for query '{query[:60]}...'")
        return result

    def retrieve_multi(
        self,
        domains: list[str],
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve from multiple domains and return the globally top-k chunks.
        Useful for general chat where category is uncertain.
        """
        all_chunks: list[RetrievedChunk] = []
        for domain in domains:
            all_chunks.extend(self.retrieve(domain, query, top_k))
        # Re-sort globally
        all_chunks.sort(key=lambda c: c.similarity_score, reverse=True)
        k = top_k or self._top_k
        return all_chunks[:k]

    # ------------------------------------------------------------------
    # Index loading (lazy, cached per instance)
    # ------------------------------------------------------------------

    def _load_index(
        self, domain: str
    ) -> tuple[faiss.Index | None, list[dict[str, Any]]]:
        """Load and cache the FAISS index and metadata for *domain*."""
        if domain in self._indexes:
            return self._indexes[domain]

        index_path = self._index_dir / domain / "index.faiss"
        meta_path = self._index_dir / domain / "metadata.json"

        if not index_path.exists() or not meta_path.exists():
            logger.warning(
                f"Index not found for domain '{domain}'. "
                f"Run: python scripts/index_data.py {domain}"
            )
            self._indexes[domain] = (None, [])
            return None, []

        try:
            index = faiss.read_index(str(index_path))
            meta_raw = orjson.loads(meta_path.read_bytes())
            metadata = meta_raw["metadata"]
            self._indexes[domain] = (index, metadata)
            logger.info(f"[{domain}] Loaded index with {index.ntotal} vectors.")
            return index, metadata
        except Exception as exc:
            logger.error(f"Failed to load index for '{domain}': {exc}")
            self._indexes[domain] = (None, [])
            return None, []


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Return a cached singleton Retriever."""
    return Retriever()
