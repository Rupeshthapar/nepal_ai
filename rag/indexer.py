"""
rag/indexer.py
--------------
Builds, saves, and loads FAISS indexes from JSON knowledge-base files.

Knowledge base JSON format (one file per domain):
  [
    {
      "id": "const_art_1",
      "title": "Article 1 - Name of Nepal",
      "content_en": "Nepal is an independent, indivisible sovereign state...",
      "content_np": "नेपाल एक स्वतन्त्र, अविभाज्य, सार्वभौमसत्ता सम्पन्न...",
      "category": "constitution",
      "tags": ["sovereignty", "state", "name"],
      "source_name": "Constitution of Nepal 2015",
      "effective_date": "2015-09-20",
      "version": "1.0",
      "amendment_history": []
    },
    ...
  ]

Each document is split into chunks and embedded.
Index files (.faiss + .meta.json) are stored in rag/knowledge_bases/<domain>/.

Usage:
  from rag.indexer import KnowledgeIndexer
  indexer = KnowledgeIndexer()
  indexer.build_index("legal")      # reads data/legal/*.json
  indexer.build_index("history")
  indexer.build_index("cultural")
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import orjson
from loguru import logger

from core.config import get_settings
from rag.embedder import get_embedder


_MAX_CHUNK_CHARS = 600   # characters per chunk (≈ 120 words)
_CHUNK_OVERLAP = 80      # overlap between consecutive chunks


def _split_into_chunks(text: str, max_chars: int = _MAX_CHUNK_CHARS, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """
    Split *text* into overlapping chunks of at most *max_chars* characters.
    Prefers splitting at sentence boundaries (Devanagari '।' or ASCII '.').
    """
    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[।.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            # Start new chunk with overlap from the end of current
            current = current[-overlap:] + " " + sent if current else sent
    if current:
        chunks.append(current)
    return chunks if chunks else [text[:max_chars]]


class KnowledgeIndexer:
    """
    Manages FAISS index creation and persistence for each knowledge domain.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._data_dir = cfg.data_dir
        self._index_dir = cfg.index_dir
        self._embedder = get_embedder()

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def build_index(self, domain: str) -> None:
        """
        Read all JSON files in data/<domain>/, embed their content,
        and write a FAISS flat-IP index + metadata file to
        rag/knowledge_bases/<domain>/.

        Args:
            domain: one of 'legal', 'history', 'cultural'
        """
        source_dir = self._data_dir / domain
        if not source_dir.exists():
            logger.warning(f"Data directory {source_dir} does not exist — skipping.")
            return

        documents = self._load_documents(source_dir)
        if not documents:
            logger.warning(f"No documents found in {source_dir}.")
            return

        chunks, metadata = self._chunk_documents(documents)
        logger.info(f"[{domain}] {len(documents)} docs → {len(chunks)} chunks")

        vectors = self._embedder.embed(chunks)
        index = faiss.IndexFlatIP(self._embedder.dimension)
        index.add(vectors)

        out_dir = self._index_dir / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(out_dir / "index.faiss"))

        with open(out_dir / "metadata.json", "wb") as f:
            f.write(orjson.dumps({"chunks": chunks, "metadata": metadata}))

        logger.info(f"[{domain}] Index saved to {out_dir}")

    def build_all(self) -> None:
        """Rebuild indexes for all three domains."""
        for domain in ("legal", "history", "cultural"):
            self.build_index(domain)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_documents(self, directory: Path) -> list[dict[str, Any]]:
        """Load all .json files from *directory* and return as a flat list."""
        docs: list[dict[str, Any]] = []
        for path in sorted(directory.glob("*.json")):
            try:
                data = orjson.loads(path.read_bytes())
                if isinstance(data, list):
                    docs.extend(data)
                elif isinstance(data, dict):
                    docs.append(data)
            except Exception as exc:
                logger.error(f"Failed to load {path}: {exc}")
        return docs

    def _chunk_documents(
        self, documents: list[dict[str, Any]]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """
        Expand documents into text chunks for embedding.
        Each chunk's metadata includes the parent document's fields so
        the retriever can return them as citations.

        We embed the concatenation of the English and Nepali text so that
        queries in either language can retrieve the chunk.
        """
        all_chunks: list[str] = []
        all_meta: list[dict[str, Any]] = []

        for doc in documents:
            doc_id = doc.get("id", "unknown")
            title = doc.get("title", "")
            content_en = doc.get("content_en", "")
            content_np = doc.get("content_np", "")

            # Build a combined text for embedding (bilingual signal)
            combined = f"{title}\n{content_en}\n{content_np}".strip()
            chunks = _split_into_chunks(combined)

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_meta.append(
                    {
                        "chunk_id": f"{doc_id}__c{i}",
                        "source_id": doc_id,
                        "title": title,
                        "content": chunk,
                        "content_en": content_en,
                        "content_np": content_np,
                        "category": doc.get("category", ""),
                        "source_name": doc.get("source_name", ""),
                        "effective_date": doc.get("effective_date"),
                        "version": doc.get("version"),
                        "amendment_history": doc.get("amendment_history", []),
                        "tags": doc.get("tags", []),
                    }
                )

        return all_chunks, all_meta
