"""Auth: public health, localhost trust, remote Bearer enforcement."""
from __future__ import annotations

import pytest


async def test_healthz_is_public(local_client, remote_client):
    async with local_client() as c:
        response = await c.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert set(data["tools"]) == {
            "remember", "recall", "forget", "profile", "list", "ingest_turn",
            "propose_memory", "list_candidates", "review_candidate",
            "note_fact", "kg_impact", "add_guardrail", "guardrail_check",
        }
    async with remote_client() as c:
        assert (await c.get("/healthz")).status_code == 200
        assert (await c.get("/api/status")).status_code == 401


async def test_remote_requires_bearer(remote_client):
    async with remote_client() as c:
        assert (await c.get("/api/status")).status_code == 401
        response = await c.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert response.status_code == 401
        assert response.json()["error"] == "unauthorized"


async def test_remote_valid_bearer(remote_client):
    async with remote_client(token="tok_a") as c:
        response = await c.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert data["identity"]["tenant_id"] == "tenant_a"
        assert data["identity"]["auth_mode"] == "bearer"


async def test_remote_bad_bearer(remote_client):
    async with remote_client(token="not-a-real-token") as c:
        assert (await c.get("/api/status")).status_code == 401


async def test_localhost_no_auth(local_client):
    async with local_client() as c:
        response = await c.get("/api/status")
        assert response.status_code == 200
        assert response.json()["identity"]["auth_mode"] == "localhost"


async def test_localhost_header_scope_override(local_client):
    async with local_client() as c:
        response = await c.get(
            "/api/status",
            headers={"X-Tiermem-Tenant": "local_t", "X-Tiermem-Project": "lp"},
        )
        assert response.status_code == 200
        identity = response.json()["identity"]
        assert identity["tenant_id"] == "local_t"
        assert identity["project_id"] == "lp"


async def test_remote_protected_paths(remote_client):
    async with remote_client() as c:
        root = await c.get("/")
        assert root.status_code == 302
        assert root.headers["location"] == "/login"
        assert "basic" not in root.headers.get("www-authenticate", "").lower()
        for path in ("/api/memories", "/api/config"):
            assert (await c.get(path)).status_code == 401


async def test_proxied_request_not_trusted_as_localhost(local_client):
    async with local_client() as c:
        response = await c.get("/", headers={"X-Forwarded-Proto": "https"})
        assert response.status_code == 302
        assert response.headers["location"] == "/login"
        mcp = await c.post(
            "/mcp",
            headers={"X-Forwarded-Proto": "https"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert mcp.status_code == 401


async def test_web_login_logout_flow(app, config, remote_client):
    config.web_auth_username = "admin"
    config.web_auth_password = "correct-horse-battery"
    config.web_auth_secret = "test-signing-secret-0123456789abcdef"
    async with remote_client() as c:
        login_page = await c.get("/login")
        assert login_page.status_code == 200
        assert "text/html" in login_page.headers["content-type"]
        body = login_page.text
        assert "登录控制台" in body
        assert "记住登录状态 30 天" in body
        assert "/api/web-auth/login" in body

        me = await c.get("/api/web-auth/me")
        assert me.status_code == 200
        assert me.json()["authenticated"] is False

        wrong = await c.post(
            "/api/web-auth/login",
            json={"username": "admin", "password": "nope", "remember": True},
        )
        assert wrong.status_code == 401
        assert "用户名或密码错误" in wrong.json()["error"]

        ok = await c.post(
            "/api/web-auth/login",
            json={"username": "admin", "password": "correct-horse-battery", "remember": True},
        )
        assert ok.status_code == 200
        assert ok.json()["ok"] is True
        cookie = ok.headers.get("set-cookie", "")
        assert "tiermem_session=" in cookie
        assert "HttpOnly" in cookie
        assert "Secure" in cookie
        assert "SameSite=Lax" in cookie
        assert "Max-Age=2592000" in cookie

        me = await c.get("/api/web-auth/me")
        assert me.json()["authenticated"] is True
        assert me.json()["username"] == "admin"
        assert me.json()["auth_mode"] == "web-session"

        status_resp = await c.get("/api/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["identity"]["auth_mode"] == "web-session"

        listing = await c.get("/api/memories", params={"scope": "all", "limit": 500})
        assert listing.status_code == 200
        assert listing.json()["total"] >= 0

        out = await c.post("/api/web-auth/logout")
        assert out.status_code == 200
        assert "Max-Age=0" in out.headers.get("set-cookie", "")
        assert (await c.get("/api/status")).status_code == 401
        redirected = await c.get("/")
        assert redirected.status_code == 302
        assert redirected.headers["location"] == "/login"


async def test_web_login_rate_limit(app, config, remote_client):
    config.web_auth_username = "admin"
    config.web_auth_password = "correct-horse-battery"
    config.web_auth_secret = "test-signing-secret-0123456789abcdef"
    async with remote_client() as c:
        for _ in range(10):
            response = await c.post(
                "/api/web-auth/login",
                json={"username": "admin", "password": "wrong", "remember": False},
            )
            assert response.status_code == 401
        blocked = await c.post(
            "/api/web-auth/login",
            json={"username": "admin", "password": "correct-horse-battery", "remember": False},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers.get("retry-after", "0")) > 0
