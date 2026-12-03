"""Auth: public health, localhost trust, remote Bearer enforcement."""
from __future__ import annotations

import pytest


async def test_healthz_is_public(local_client, remote_client):
    async with local_client() as c:
        response = await c.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert set(data["tools"]) == {"remember", "recall", "forget", "profile", "list", "ingest_turn"}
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


@pytest.mark.parametrize("path", ["/", "/api/memories", "/api/config"])
async def test_remote_each_protected_path(path, remote_client):
    async with remote_client() as c:
        assert (await c.get(path)).status_code == 401
