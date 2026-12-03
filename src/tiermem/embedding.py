"""Optional OpenAI-compatible embedding client (e.g. ModelScope BAAI/bge-m3).

No local model, no numpy, no external vector database. If unconfigured or the
endpoint fails, every call fails open to an empty result and the server keeps
working with lexical FTS5/BM25 + time decay + 1-hop knowledge graph scoring.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

import httpx

logger = logging.getLogger("tiermem.embedding")


class EmbeddingClient:
    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "BAAI/bge-m3",
        dim: int = 1024,
        timeout: float = 20.0,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or "BAAI/bge-m3"
        self.dim = int(dim or 0)
        self.timeout = float(timeout or 20.0)

    def reconfigure(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dim: int | None = None,
        timeout: float | None = None,
    ) -> None:
        if base_url is not None:
            self.base_url = (base_url or "").rstrip("/")
        if api_key is not None:
            self.api_key = api_key
        if model is not None:
            self.model = model or "BAAI/bge-m3"
        if dim is not None:
            self.dim = int(dim)
        if timeout is not None:
            self.timeout = float(timeout)

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.available,
            "base_url": self.base_url,
            "model": self.model,
            "dim": self.dim,
            "has_key": bool(self.api_key),
        }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = [str(t or "") for t in texts]
        if not self.available or not items:
            return []
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": items}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload, headers=self._headers())
                response.raise_for_status()
                data = response.json()
            vectors: list[list[float]] = []
            for row in data.get("data", []) or []:
                vector = [float(x) for x in row.get("embedding", []) or []]
                vectors.append(vector)
            if vectors and vectors[0]:
                self.dim = len(vectors[0])
            return vectors
        except Exception as exc:  # noqa: BLE001 - embedding is optional, never fatal
            logger.warning("embedding failed (fail-open): %s", exc)
            return []

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0] if vectors else []
