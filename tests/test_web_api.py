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
            assert "TierMem" in body
            assert "./app.js" in body
            assert "./i18n.js" in body
            assert "./styles.css" in body

        app_js = await c.get("/app.js")
        assert app_js.status_code == 200
        assert "javascript" in app_js.headers["content-type"]
        assert "/api/memories" in app_js.text
        assert "Antigravity" in app_js.text

        i18n_js = await c.get("/i18n.js")
        assert i18n_js.status_code == 200
        assert "javascript" in i18n_js.headers["content-type"]
        assert "记忆控制台" in i18n_js.text

        styles_css = await c.get("/styles.css")
        assert styles_css.status_code == 200
        assert "text/css" in styles_css.headers["content-type"]


async def test_status_shape(local_client):
    async with local_client() as c:
        response = await c.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["tools"] == [
            "remember", "recall", "forget", "profile", "list", "ingest_turn",
            "propose_memory", "list_candidates", "review_candidate",
            "note_fact", "kg_impact", "add_guardrail", "guardrail_check",
        ]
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


async def test_ui_uses_session_cookie_and_logout(local_client):
    async with local_client() as c:
        html = (await c.get("/")).text
        app_js = (await c.get("/app.js")).text
        i18n_js = (await c.get("/i18n.js")).text
    combined = html + "\n" + app_js + "\n" + i18n_js
    assert 'credentials: "same-origin"' in app_js
    assert "/api/web-auth/logout" in app_js
    assert "退出登录" in i18n_js
    assert 'id="authModal"' not in html
    assert "tiermem.token" not in combined
