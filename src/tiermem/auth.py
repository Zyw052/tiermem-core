"""Authentication and identity resolution for tiermem-core.

* ``/healthz``, ``/login``, static UI assets and ``/api/web-auth/*`` are public.
* ``/mcp``, ``/sse``, ``/messages/`` require ``Authorization: Bearer <token>``
  (static tokens from ``TIERMEM_TOKENS``); localhost trust applies only to
  direct, non-proxied loopback requests when ``TIERMEM_ALLOW_LOCALHOST`` is on.
* Web UI routes and APIs accept either a valid signed Web Session cookie or a
  Bearer token. Unauthenticated browser navigation redirects to ``/login``.
"""
from __future__ import annotations

import ipaddress
import json
import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from . import web_auth
from .config import Config

logger = logging.getLogger("tiermem.auth")

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient", "testserver"}
_PUBLIC_EXACT = {
    "/healthz",
    "/login",
    "/app.js",
    "/i18n.js",
    "/styles.css",
    "/api/web-auth/login",
    "/api/web-auth/logout",
    "/api/web-auth/me",
}
_PROXY_MARKER_HEADERS = ("x-forwarded-for", "x-forwarded-proto", "x-real-ip")

_CURRENT: ContextVar[Identity | None] = ContextVar("tiermem.identity", default=None)


@dataclass(frozen=True)
class Identity:
    tenant_id: str
    project_id: str
    agent_id: str
    user_id: str = ""
    team_id: str = ""
    auth_mode: str = "localhost"
    token: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "project_id": self.project_id,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "team_id": self.team_id,
            "auth_mode": self.auth_mode,
        }


def _is_loopback_bind_host(host: Any) -> bool:
    text = str(host or "").strip().lower()
    if text in {"localhost", ""}:
        return True
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _split_host(value: Any) -> tuple[str, str]:
    """Return a normalized Host hostname/port, rejecting ambiguous forms."""
    text = str(value or "").strip().lower()
    if not text or any(char in text for char in "/\\@") or any(
        char.isspace() for char in text
    ):
        return "", ""
    host = text
    port = ""
    if text.startswith("["):
        closing = text.find("]")
        if closing < 0:
            return "", ""
        host = text[1:closing]
        suffix = text[closing + 1:]
        if suffix:
            if not suffix.startswith(":"):
                return "", ""
            port = suffix[1:]
    elif text.count(":") == 1:
        host, port = text.rsplit(":", 1)
    if port and port != "*" and not port.isdigit():
        return "", ""
    host = host.rstrip(".")
    try:
        host = ipaddress.ip_address(host).compressed
    except ValueError:
        if not host or ".".join(host.split(".")) != host:
            return "", ""
    return host, port


def _configured_hosts(config: Config) -> list[str]:
    values = [
        part.strip().lower()
        for part in str(config.allowed_hosts or "").split(",")
        if part.strip()
    ]
    return list(dict.fromkeys(values))


def _configured_origins(config: Config) -> list[str]:
    values = [
        part.strip().lower()
        for part in str(getattr(config, "allowed_origins", "") or "").split(",")
        if part.strip()
    ]
    return list(dict.fromkeys(values))


def _host_literal(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def _origin_pattern_variants(entry: str) -> list[str]:
    value = entry.strip().lower().rstrip("/")
    if not value:
        return []
    try:
        parsed = urlsplit(value)
        parsed.port
    except ValueError:
        return []
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return []
    variants = [value]
    if parsed.port is None and not value.endswith(":*"):
        variants.append(value + ":*")
    return variants


def host_allowed_for_localhost(config: Config, raw_host: str) -> bool:
    """DNS-rebinding guard applied before granting implicit local identity."""
    host, port = _split_host(raw_host)
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        if ipaddress.ip_address(host).is_loopback:
            return True
    except ValueError:
        pass
    for entry in _configured_hosts(config):
        allowed_host, allowed_port = _split_host(entry)
        if host == allowed_host and (
            not allowed_port or allowed_port == "*" or allowed_port == port
        ):
            return True
    return False


def mcp_allowed_hosts(config: Config) -> list[str]:
    """Host patterns for the MCP SDK's transport DNS-rebinding guard."""
    values = [
        "localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*",
        "[::1]", "[::1]:*",
    ]
    for entry in _configured_hosts(config):
        host, port = _split_host(entry)
        if not host:
            continue
        base = _host_literal(host)
        if port in {"", "*"}:
            values.extend([base, f"{base}:*"])
        else:
            values.append(f"{base}:{port}")
    return list(dict.fromkeys(values))


def mcp_allowed_origins(config: Config) -> list[str]:
    """Origin patterns for the MCP SDK's transport DNS-rebinding guard.

    Loopback origins are always allowed. Origins derived from configured
    ``TIERMEM_ALLOWED_HOSTS`` entries plus explicit ``TIERMEM_ALLOWED_ORIGINS``
    values let reverse-proxied MCP clients send a matching ``Origin`` header.
    """
    values = [
        "http://localhost", "http://localhost:*",
        "http://127.0.0.1", "http://127.0.0.1:*",
        "http://[::1]", "http://[::1]:*",
        "https://localhost", "https://localhost:*",
        "https://127.0.0.1", "https://127.0.0.1:*",
        "https://[::1]", "https://[::1]:*",
    ]
    for entry in _configured_hosts(config):
        host, port = _split_host(entry)
        if not host:
            continue
        base = _host_literal(host)
        for scheme in ("https", "http"):
            if port and port != "*":
                values.append(f"{scheme}://{base}:{port}")
            else:
                values.extend([f"{scheme}://{base}", f"{scheme}://{base}:*"])
    for entry in _configured_origins(config):
        values.extend(_origin_pattern_variants(entry))
    return list(dict.fromkeys(values))


def _origin_matches(origin: str, scheme: str, raw_host: str) -> bool:
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    if parsed.path not in {"", "/"}:
        return False
    host, port = _split_host(raw_host)
    origin_host, origin_port = _split_host(parsed.netloc)
    scheme_s = str(scheme or "http").lower()
    origin_scheme = parsed.scheme.lower()
    expected_port = int(port) if port.isdigit() else (443 if scheme_s == "https" else 80)
    actual_port = (
        int(origin_port) if origin_port.isdigit()
        else (443 if origin_scheme == "https" else 80)
    )
    return bool(
        host and origin_host == host and origin_scheme == scheme_s
        and actual_port == expected_port
    )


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
        if self.config.allow_localhost and not _is_loopback_bind_host(self.config.host):
            logger.warning(
                "SECURITY WARNING: localhost trust (TIERMEM_ALLOW_LOCALHOST=true) is "
                "enabled while binding to non-loopback host %r; any client that can "
                "reach this listener may access TierMem without authentication. "
                "Bind to 127.0.0.1 or set TIERMEM_ALLOW_LOCALHOST=false.",
                self.config.host,
            )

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
    def _headers(scope: dict[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, value in scope.get("headers", []) or []:
            try:
                out[key.decode("latin-1").lower()] = value.decode("latin-1")
            except (AttributeError, UnicodeDecodeError):
                continue
        return out

    @staticmethod
    def _client_host(scope: dict[str, Any]) -> str:
        client = scope.get("client")
        if isinstance(client, (list, tuple)) and client:
            return str(client[0])
        return ""

    def _is_proxied(self, headers: dict[str, str]) -> bool:
        return any(headers.get(name) for name in _PROXY_MARKER_HEADERS)

    @staticmethod
    def _cookie(scope: dict[str, Any], name: str) -> str:
        raw = AuthMiddleware._header(scope, "cookie")
        if not raw:
            return ""
        for part in raw.split(";"):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            if key.strip() == name:
                return value.strip()
        return ""

    @staticmethod
    async def _json(
        send, status: int, body: dict[str, Any], extra: list | None = None
    ) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(payload)).encode("ascii")),
        ]
        if extra:
            headers.extend(extra)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": payload})

    @staticmethod
    async def _redirect(send, location: str) -> None:
        headers = [
            (b"location", location.encode("ascii")),
            (b"content-length", b"0"),
            (b"cache-control", b"no-store"),
        ]
        await send({"type": "http.response.start", "status": 302, "headers": headers})
        await send({"type": "http.response.body", "body": b""})

    def _resolve_bearer(self, token: str) -> Identity | None:
        entry = self.config.tokens.get(token)
        if not entry:
            return None
        return Identity(
            tenant_id=entry.get("tenant") or self.config.default_tenant,
            project_id=entry.get("project") or self.config.default_project,
            agent_id=entry.get("agent") or self.config.default_agent,
            user_id=entry.get("user") or "",
            team_id=entry.get("team") or "",
            auth_mode="bearer",
            token=token,
        )

    def _resolve_session(self, scope: dict[str, Any]) -> Identity | None:
        if not self.config.web_auth_secret:
            return None
        value = self._cookie(scope, web_auth.COOKIE_NAME)
        if not value:
            return None
        payload = web_auth.verify_session_token(value, self.config.web_auth_secret)
        if not payload:
            return None
        username = str(payload.get("sub") or "")
        if (
            self.config.web_auth_username
            and username != self.config.web_auth_username
        ):
            return None
        return Identity(
            tenant_id=self.config.default_tenant,
            project_id=self.config.default_project,
            agent_id=self.config.default_agent,
            user_id=username,
            auth_mode="web-session",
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
            team_id=self._header(scope, "x-tiermem-team") or "",
            auth_mode="localhost",
        )

    def _session_csrf_denied(
        self, scope: dict[str, Any], headers: dict[str, str], method: str
    ) -> bool:
        """Reject cross-origin or simple-form writes made with Web cookies."""
        if method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return False
        peer = self._client_host(scope)
        scheme = str(scope.get("scheme") or "http")
        if web_auth.is_trusted_proxy(peer, self.config.trusted_proxies):
            forwarded = headers.get("x-forwarded-proto", "")
            if forwarded:
                scheme = forwarded.split(",", 1)[0].strip().lower() or scheme
        origin = headers.get("origin", "").strip()
        if origin:
            return not _origin_matches(origin, scheme, headers.get("host", ""))
        fetch_site = headers.get("sec-fetch-site", "").strip().lower()
        if fetch_site in {"cross-site", "same-site"}:
            return True
        content_type = headers.get("content-type", "").lower()
        requested_with = headers.get("x-tiermem-requested-with", "").lower()
        return not (
            content_type.startswith("application/json")
            or requested_with == "xmlhttprequest"
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()
        if path in _PUBLIC_EXACT:
            await self.app(scope, receive, send)
            return

        headers = self._headers(scope)
        host = self._client_host(scope)
        is_local = host in _LOOPBACK and not self._is_proxied(headers)
        is_mcp = (
            path == "/mcp"
            or path.startswith("/mcp/")
            or path == "/sse"
            or path.startswith("/sse/")
            or path.startswith("/messages/")
        )
        is_api = path.startswith("/api/") or path.startswith("/v1/")

        raw = headers.get("authorization", "")
        token = raw[7:].strip() if raw.lower().startswith("bearer ") else ""

        identity: Identity | None = None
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
        else:
            identity = self._resolve_session(scope)
            if identity is None and is_local and self.config.allow_localhost:
                if not host_allowed_for_localhost(
                    self.config, headers.get("host", "")
                ):
                    await self._json(
                        send,
                        421,
                        {
                            "error": "invalid_host",
                            "message": (
                                "Host is not allowed for localhost authentication; "
                                "configure TIERMEM_ALLOWED_HOSTS explicitly"
                            ),
                        },
                    )
                    return
                identity = self._local_identity(scope)

        if identity is None:
            if is_mcp:
                await self._json(
                    send,
                    401,
                    {"error": "unauthorized", "message": "bearer token required"},
                    extra=[(b"www-authenticate", b'Bearer realm="tiermem"')],
                )
                return
            if not is_api and method in {"GET", "HEAD"}:
                await self._redirect(send, "/login")
                return
            await self._json(
                send,
                401,
                {"error": "unauthorized", "message": "authentication required"},
            )
            return

        if (
            identity.auth_mode == "web-session"
            and self._session_csrf_denied(scope, headers, method)
        ):
            await self._json(
                send,
                403,
                {"error": "csrf_rejected", "message": "same-origin Web write required"},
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
