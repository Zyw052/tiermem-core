"""Browser session authentication for the embedded Web UI.

Credentials and the HMAC signing secret are supplied via environment variables
(``TIERMEM_WEB_USERNAME``, ``TIERMEM_WEB_PASSWORD``, ``TIERMEM_WEB_AUTH_SECRET``).
Session cookies carry a signed, expiring payload and never expose the secret.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import threading
import time
from typing import Any

COOKIE_NAME = "tiermem_session"
REMEMBER_DAYS = 30
SESSION_HOURS = 12
RATE_WINDOW_SECONDS = 300
RATE_MAX_FAILURES = 10
DEFAULT_TRUSTED_PROXIES = "127.0.0.1,::1"
MAX_TRACKED_IPS = 4096


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def constant_time_equal(left: str, right: str) -> bool:
    lhs = str(left or "").encode("utf-8")
    rhs = str(right or "").encode("utf-8")
    return bool(hmac.compare_digest(lhs, rhs))


def verify_credentials(username: str, password: str, expected_user: str, expected_password: str) -> bool:
    if not expected_user or not expected_password:
        return False
    user_ok = constant_time_equal(username, expected_user)
    pass_ok = constant_time_equal(password, expected_password)
    return bool(user_ok & pass_ok)


def create_session_token(username: str, secret: str, ttl_seconds: int) -> str:
    now = int(time.time())
    payload = {"sub": username, "iat": now, "exp": now + int(ttl_seconds)}
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    body = _b64e(raw)
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    return body + "." + _b64e(sig)


def verify_session_token(token: str, secret: str) -> dict[str, Any] | None:
    if not token or not secret or "." not in token:
        return None
    body, sig_part = token.rsplit(".", 1)
    try:
        expected = hmac.new(
            secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
        provided = _b64d(sig_part)
    except (ValueError, UnicodeEncodeError):
        return None
    if not hmac.compare_digest(expected, provided):
        return None
    try:
        payload = json.loads(_b64d(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or int(exp) <= int(time.time()):
        return None
    if not str(payload.get("sub") or ""):
        return None
    return payload


def build_cookie_header(
    name: str,
    value: str,
    *,
    max_age: int | None,
    secure: bool = True,
) -> str:
    parts = [f"{name}={value}", "Path=/", "HttpOnly"]
    if secure:
        parts.append("Secure")
    parts.append("SameSite=Lax")
    if max_age is not None:
        parts.append(f"Max-Age={int(max_age)}")
    return "; ".join(parts)


def build_expired_cookie_header(name: str, *, secure: bool = True) -> str:
    parts = [f"{name}=", "Path=/", "Max-Age=0",
             "Expires=Thu, 01 Jan 1970 00:00:00 GMT", "HttpOnly"]
    if secure:
        parts.append("Secure")
    parts.append("SameSite=Lax")
    return "; ".join(parts)


def _header(headers: dict[str, str] | None, name: str) -> str:
    if not headers:
        return ""
    direct = headers.get(name)
    if direct is not None:
        return str(direct)
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target:
            return str(value)
    return ""


def _trusted_networks(trusted_proxies: Any) -> list[Any]:
    if trusted_proxies is None:
        trust = DEFAULT_TRUSTED_PROXIES
    elif isinstance(trusted_proxies, str):
        trust = trusted_proxies
    else:
        trust = ",".join(str(item) for item in trusted_proxies)
    text = str(trust or "").strip()
    if not text or text.lower() in {"none", "off", "false"}:
        return []
    networks: list[Any] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return networks


def is_trusted_proxy(host: str, trusted_proxies: Any = None) -> bool:
    text = str(host or "").strip()
    if not text:
        return False
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if "%" in text:
        text = text.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    if address.version == 6 and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    for network in _trusted_networks(trusted_proxies):
        if address.version == network.version and address in network:
            return True
    return False


def client_ip(
    headers: dict[str, str],
    fallback: str = "",
    *,
    peer: str | None = None,
    trusted_proxies: Any = None,
) -> str:
    peer_host = str(peer if peer is not None else fallback or "").strip()
    if is_trusted_proxy(peer_host, trusted_proxies):
        real = _header(headers, "x-real-ip").strip()
        if real:
            candidate = real.split(",")[0].strip()
            if candidate:
                return candidate
        forwarded = _header(headers, "x-forwarded-for").strip()
        if forwarded:
            candidate = forwarded.split(",")[0].strip()
            if candidate:
                return candidate
    return peer_host or "unknown"


def resolve_cookie_secure(
    *,
    scheme: str = "",
    headers: dict[str, str] | None = None,
    peer: str = "",
    trusted_proxies: Any = None,
    override: str = "auto",
) -> bool:
    mode = str(override or "auto").strip().lower()
    if mode in {"true", "1", "yes", "on"}:
        return True
    if mode in {"false", "0", "no", "off"}:
        return False
    if str(scheme or "").strip().lower() == "https":
        return True
    if is_trusted_proxy(peer, trusted_proxies):
        proto = _header(headers, "x-forwarded-proto").strip()
        if proto and proto.split(",")[0].strip().lower() == "https":
            return True
    return False


class LoginRateLimiter:
    """Per-IP failure counter: RATE_MAX_FAILURES failures in RATE_WINDOW_SECONDS."""

    def __init__(
        self,
        *,
        max_failures: int = RATE_MAX_FAILURES,
        window_seconds: int = RATE_WINDOW_SECONDS,
        max_tracked_ips: int = MAX_TRACKED_IPS,
    ) -> None:
        self.max_failures = int(max_failures)
        self.window_seconds = int(window_seconds)
        self.max_tracked_ips = max(1, int(max_tracked_ips))
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._last_sweep = 0.0

    def _prune(self, key: str, now: float) -> list[float]:
        items = self._failures.get(key, [])
        cutoff = now - self.window_seconds
        kept = [ts for ts in items if ts > cutoff]
        if kept:
            self._failures[key] = kept
        else:
            self._failures.pop(key, None)
        return kept

    def _prune_all_locked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        stale = [
            key for key, items in list(self._failures.items())
            if not any(ts > cutoff for ts in items)
        ]
        for key in stale:
            self._failures.pop(key, None)
        self._last_sweep = now

    def _sweep_locked(self, now: float) -> None:
        interval = max(1, min(self.window_seconds, 60))
        if now - self._last_sweep >= interval:
            self._prune_all_locked(now)

    def _ensure_capacity_locked(self, key: str) -> None:
        if key in self._failures:
            return
        while len(self._failures) >= self.max_tracked_ips:
            self._failures.pop(next(iter(self._failures)), None)

    def retry_after(self, key: str) -> int:
        now = time.time()
        with self._lock:
            self._sweep_locked(now)
            items = self._prune(key, now)
            if len(items) < self.max_failures:
                return 0
            oldest = min(items)
            return max(1, int(self.window_seconds - (now - oldest)) + 1)

    def record_failure(self, key: str) -> None:
        now = time.time()
        with self._lock:
            self._sweep_locked(now)
            items = self._prune(key, now)
            self._ensure_capacity_locked(key)
            items.append(now)
            self._failures[key] = items

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
