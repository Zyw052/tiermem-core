"""Optional OpenAI-compatible embedding client (e.g. ModelScope BAAI/bge-m3).

No local model, no numpy, no external vector database. If unconfigured or the
endpoint fails, every call fails open to an empty result and the server keeps
working with lexical FTS5/BM25 + time decay + 1-hop knowledge graph scoring.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from typing import Any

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
        transport: Any = None,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or "BAAI/bge-m3"
        self.dim = int(dim or 0)
        self.timeout = float(timeout or 20.0)
        self.transport = transport
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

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

    def _get_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        async with self._get_lock(loop):
            client = self._client
            if client is not None and not client.is_closed and self._client_loop is loop:
                return client
            if client is not None:
                old_loop = self._client_loop
                self._client = None
                self._client_loop = None
                if old_loop is None or not old_loop.is_closed():
                    try:
                        await client.aclose()
                    except Exception:  # noqa: BLE001 - old-loop cleanup is best effort
                        pass
            kwargs: dict[str, Any] = {}
            if self.transport is not None:
                kwargs["transport"] = self.transport
            client = httpx.AsyncClient(**kwargs)
            self._client = client
            self._client_loop = loop
            return client

    async def aclose(self) -> None:
        client = self._client
        loop = self._client_loop
        self._client = None
        self._client_loop = None
        if client is not None and not client.is_closed:
            if loop is None or not loop.is_closed():
                try:
                    await client.aclose()
                except Exception:  # noqa: BLE001 - shutdown cleanup is best effort
                    pass

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = [str(t or "") for t in texts]
        if not self.available or not items:
            return []
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": items}
        try:
            client = await self._get_client()
            response = await client.post(
                url, json=payload, headers=self._headers(), timeout=self.timeout
            )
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


def _short_error(exc: Exception) -> str:
    text = str(exc or "").strip().replace("\n", " ")
    return text[:240] if text else exc.__class__.__name__


async def probe_embedding(
    *,
    base_url: str = "",
    api_key: str = "",
    model: str = "BAAI/bge-m3",
    dim: int = 0,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Verify an OpenAI-compatible embedding endpoint without saving settings.

    Returns ``ok`` plus the observed vector dimension and latency, or a short
    human-readable error suitable for the Chinese Web UI.
    """
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return {"ok": False, "error": "请先填写 Embedding 服务地址（Base URL）"}
    client = EmbeddingClient(
        base_url=base,
        api_key=api_key or "",
        model=model or "BAAI/bge-m3",
        dim=dim or 0,
        timeout=float(timeout or 20.0),
    )
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=client.timeout) as http:
            response = await http.post(
                f"{base}/embeddings",
                json={"model": client.model, "input": ["tiermem embedding connectivity test"]},
                headers=client._headers(),
            )
            response.raise_for_status()
            data = response.json()
        rows = data.get("data") if isinstance(data, dict) else None
        first = (rows or [{}])[0] if isinstance(rows, list) else {}
        vector = first.get("embedding") if isinstance(first, dict) else None
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if not vector:
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "error": "接口已连通，但未返回向量数据；请检查模型名称是否正确",
            }
        return {
            "ok": True,
            "dim": len(vector),
            "latency_ms": latency_ms,
            "model": client.model,
            "base_url": base,
        }
    except httpx.HTTPStatusError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        status = exc.response.status_code if exc.response is not None else "?"
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "error": f"Embedding 服务返回 HTTP {status}；请检查地址、模型或 API Key",
        }
    except Exception as exc:  # noqa: BLE001 - surfaced to the operator as text
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "error": f"Embedding 连接失败：{_short_error(exc)}",
        }
