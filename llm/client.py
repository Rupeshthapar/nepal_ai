"""
llm/client.py
-------------
Async HTTP client for the local Ollama LLM server.
Keeps the API surface minimal — all modules call `generate()`.

Ollama must be running locally: `ollama serve`
Install the model first: `ollama pull llama3.2:3b`

Optimised for 4 GB VRAM:
  - num_ctx (context window) capped at 2048 tokens
  - num_predict (max output) capped at 512 tokens
  - temperature 0.7 for creative, 0.2 for factual tasks
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from loguru import logger

from core.config import get_settings


class OllamaClient:
    """
    Async wrapper around the Ollama /api/generate endpoint.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._base_url = cfg.ollama_base_url.rstrip("/")
        self._model = cfg.ollama_model
        self._timeout = cfg.ollama_timeout
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> str:
        """
        Send a prompt to Ollama and return the generated text.

        Args:
            prompt:      The user message / full formatted prompt.
            system:      Optional system instruction prepended to the context.
            temperature: 0.2 = factual/deterministic, 0.7 = creative.
            max_tokens:  Maximum tokens to generate (capped at 512 for VRAM).

        Returns:
            The generated response string.

        Raises:
            RuntimeError: If Ollama is unreachable or returns an error.
        """
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": min(max_tokens, 512),
                "num_ctx": 2048,       # keep within 4 GB VRAM budget
                "num_thread": 4,
                "repeat_penalty": 1.3,
                "repeat_last_n": 64,
            },
        }
        if system:
            payload["system"] = system

        try:
            resp = await self._client.post(
                f"{self._base_url}/api/generate", json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except httpx.ConnectError:
            raise RuntimeError(
                "Cannot reach Ollama. Make sure it is running: `ollama serve`"
            )
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Ollama API error {exc.response.status_code}: {exc.response.text}")

    async def health_check(self) -> bool:
        """Return True if Ollama server is reachable."""
        try:
            resp = await self._client.get(f"{self._base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    async def __aenter__(self) -> "OllamaClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._client.aclose()


# Module-level singleton (lazily created)
_ollama_client: OllamaClient | None = None


def get_llm_client() -> OllamaClient:
    """Return the module-level singleton OllamaClient."""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient()
    return _ollama_client
