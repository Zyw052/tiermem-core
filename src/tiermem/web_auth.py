"""Browser session authentication for the embedded Web UI.

Credentials and the HMAC signing secret are supplied via environment variables
(``TIERMEM_WEB_USERNAME``, ``TIERMEM_WEB_PASSWORD``, ``TIERMEM_WEB_AUTH_SECRET``).
Session cookies carry a signed, expiring payload and never expose the secret.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from typing import Any

COOKIE_NAME = "tiermem_session"
REMEMBER_DAYS = 30
SESSION_HOURS = 12
RATE_WINDOW_SECONDS = 300
RATE_MAX_FAILURES = 10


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
) -> str:
    parts = [f"{name}={value}", "Path=/", "HttpOnly", "Secure", "SameSite=Lax"]
    if max_age is not None:
        parts.append(f"Max-Age={int(max_age)}")
    return "; ".join(parts)


def build_expired_cookie_header(name: str) -> str:
    return (
        f"{name}=; Path=/; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; "
        "HttpOnly; Secure; SameSite=Lax"
    )


def client_ip(headers: dict[str, str], fallback: str = "") -> str:
    real = (headers.get("x-real-ip") or "").strip()
    if real:
        return real.split(",")[0].strip()
    forwarded = (headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return (fallback or "").strip() or "unknown"


class LoginRateLimiter:
    """Per-IP failure counter: RATE_MAX_FAILURES failures in RATE_WINDOW_SECONDS."""

    def __init__(
        self,
        *,
        max_failures: int = RATE_MAX_FAILURES,
        window_seconds: int = RATE_WINDOW_SECONDS,
    ) -> None:
        self.max_failures = int(max_failures)
        self.window_seconds = int(window_seconds)
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> list[float]:
        items = self._failures.get(key, [])
        cutoff = now - self.window_seconds
        kept = [ts for ts in items if ts > cutoff]
        if kept:
            self._failures[key] = kept
        else:
            self._failures.pop(key, None)
        return kept

    def retry_after(self, key: str) -> int:
        now = time.time()
        with self._lock:
            items = self._prune(key, now)
            if len(items) < self.max_failures:
                return 0
            oldest = min(items)
            return max(1, int(self.window_seconds - (now - oldest)) + 1)

    def record_failure(self, key: str) -> None:
        now = time.time()
        with self._lock:
            items = self._prune(key, now)
            items.append(now)
            self._failures[key] = items

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
