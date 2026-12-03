"""Embedded Web UI and REST surface."""
from __future__ import annotations

import os


async def test_ui_served(local_client):
    async with local_client() as c:
        for path in ("/", "/ui"):
            response = await c.get(path)
            assert response.status_code == 200
            assert "text/html" in response.headers["content-type"]
            body = response.text
            assert "tiermem" in body
            assert "/api/memories" in body
            assert "Antigravity" in body


async def test_status_shape(local_client):
    async with local_client() as c:
        response = await c.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["tools"] == ["remember", "recall", "forget", "profile", "list", "ingest_turn"]
        assert data["endpoints"]["mcp"] == "/mcp"
        assert data["stats"]["fts5"] is True
        assert "embedding" in data


async def test_memory_crud(local_client):
    async with local_client() as c:
        created = await c.post(
            "/api/memories",
            json={
                "text": "web ui memory alpha",
                "scope": "project",
                "project": "webp",
                "agent": "weba",
                "tags": "demo, ui",
            },
        )
        assert created.status_code == 200
        body = created.json()
        assert body["ok"] is True
        record_id = body["id"]

        listing = await c.get("/api/memories", params={"query": "alpha", "project": "webp", "agent": "weba"})
        assert listing.status_code == 200
        data = listing.json()
        assert data["total"] == 1
        assert data["items"][0]["id"] == record_id
        assert data["items"][0]["tags"] == ["demo", "ui"]

        deleted = await c.delete(f"/api/memories/{record_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] == 1

        listing = await c.get("/api/memories", params={"query": "alpha"})
        assert listing.json()["total"] == 0


async def test_add_memory_validation(local_client):
    async with local_client() as c:
        response = await c.post("/api/memories", json={"text": "   "})
        assert response.status_code == 400
        assert response.json()["ok"] is False
        response = await c.post("/api/memories", json={"text": "x", "scope": "invalid"})
        assert response.status_code == 400


async def test_config_get_and_set(local_client, config):
    async with local_client() as c:
        got = await c.get("/api/config")
        assert got.status_code == 200
        assert "embedding" in got.json()

        response = await c.post(
            "/api/config",
            json={
                "embedding": {
                    "base_url": "https://api-inference.modelscope.cn/v1",
                    "model": "BAAI/bge-m3",
                    "dim": 1024,
                    "api_key": "test-key-placeholder",
                },
                "half_life_days": 14,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["embedding"]["base_url"].startswith("https://")
        assert data["config"]["half_life_days"] == 14

        assert config.settings_path.is_file()
        assert os.stat(config.settings_path).st_mode & 0o777 == 0o600

        # reset embedding so later tests in this app stay lexical
        await c.post("/api/config", json={"embedding": {"base_url": ""}})


async def test_ui_does_not_override_basic_auth_with_bearer(local_client):
    """Regression: /api/* fetch must not send Bearer unless explicitly in token mode.

    nginx protects the console with HTTP Basic Auth; a stray
    ``Authorization: Bearer ...`` header overrides the browser's Basic
    credentials and makes auth_basic answer 401 in a loop.
    """
    async with local_client() as c:
        body = (await c.get("/")).text
    assert 'credentials: "same-origin"' in body
    assert 'authMode === "bearer" && token' in body
    assert 'if (token) h["Authorization"]' not in body
    assert "async function detectAuth()" in body
    assert 'localStorage.removeItem(TOKEN_KEY)' in body
