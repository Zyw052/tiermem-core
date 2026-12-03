"""Localhost-or-Bearer identity resolution.

* Loopback clients (the embedded UI, local MCP clients) are trusted by default and
  may override tenant/project/agent with ``X-Tiermem-*`` headers.
* Every other client must present ``Authorization: Bearer <token>`` matching a
  static token configured via ``TIERMEM_TOKENS``.
* ``/healthz`` is always public.
"""
from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .config import Config

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient", "testserver"}
_PUBLIC_PATHS = ("/healthz",)

_CURRENT: ContextVar["Identity | None"] = ContextVar("tiermem.identity", default=None)


@dataclass(frozen=True)
class Identity:
    tenant_id: str
    project_id: str
    agent_id: str
    user_id: str = ""
    auth_mode: str = "localhost"
    token: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "project_id": self.project_id,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "auth_mode": self.auth_mode,
        }


def current_identity(config: Config) -> Identity:
    identity = _CURRENT.get()
    if identity is not None:
        return identity
    return Identity(
        tenant_id=config.default_tenant,
        project_id=config.default_project,
        agent_id=config.default_agent,
        auth_mode="anonymous-local",
    )


class AuthMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], config: Config) -> None:
        self.app = app
        self.config = config

    @staticmethod
    def _header(scope: dict[str, Any], name: str) -> str:
        for key, value in scope.get("headers", []) or []:
            try:
                if key.decode("latin-1").lower() == name:
                    return value.decode("latin-1")
            except (AttributeError, UnicodeDecodeError):
                continue
        return ""

    @staticmethod
    def _client_host(scope: dict[str, Any]) -> str:
        client = scope.get("client")
        if isinstance(client, (list, tuple)) and client:
            return str(client[0])
        return ""

    @staticmethod
    async def _json(send, status: int, body: dict[str, Any], extra: list | None = None) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(payload)).encode("ascii")),
        ]
        if extra:
            headers.extend(extra)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": payload})

    def _resolve_bearer(self, token: str) -> Identity | None:
        entry = self.config.tokens.get(token)
        if not entry:
            return None
        return Identity(
            tenant_id=entry.get("tenant") or self.config.default_tenant,
            project_id=entry.get("project") or self.config.default_project,
            agent_id=entry.get("agent") or self.config.default_agent,
            user_id=entry.get("user") or "",
            auth_mode="bearer",
            token=token,
        )

    def _local_identity(self, scope: dict[str, Any]) -> Identity:
        return Identity(
            tenant_id=(
                self._header(scope, "x-tiermem-tenant") or self.config.default_tenant
            ),
            project_id=(
                self._header(scope, "x-tiermem-project") or self.config.default_project
            ),
            agent_id=(
                self._header(scope, "x-tiermem-agent") or self.config.default_agent
            ),
            user_id=self._header(scope, "x-tiermem-user") or "",
            auth_mode="localhost",
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        if any(path == p or path.startswith(p.rstrip("/") + "/") for p in _PUBLIC_PATHS):
            await self.app(scope, receive, send)
            return

        host = self._client_host(scope)
        is_local = host in _LOOPBACK
        raw = self._header(scope, "authorization")
        token = raw[7:].strip() if raw.lower().startswith("bearer ") else ""

        if token:
            identity = self._resolve_bearer(token)
            if identity is None:
                await self._json(
                    send,
                    401,
                    {"error": "unauthorized", "message": "invalid bearer token"},
                    extra=[(b"www-authenticate", b'Bearer realm="tiermem"')],
                )
                return
        elif is_local and self.config.allow_localhost:
            identity = self._local_identity(scope)
        else:
            await self._json(
                send,
                401,
                {"error": "unauthorized", "message": "bearer token required"},
                extra=[(b"www-authenticate", b'Bearer realm="tiermem"')],
            )
            return

        scope.setdefault("state", {})["tiermem.identity"] = identity
        ctx_token = _CURRENT.set(identity)
        try:
            await self.app(scope, receive, send)
        finally:
            try:
                _CURRENT.reset(ctx_token)
            except ValueError:
                pass
