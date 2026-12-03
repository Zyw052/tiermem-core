"""N-turn buffer, LLM consolidation, and connectivity probe (mocked LLM HTTP)."""
from __future__ import annotations

import asyncio
import json

import httpx


def _mock_llm(facts: list[dict] | None = None, *, fail_status: int = 0):
    """Return a MockTransport handler that emulates an OpenAI-compatible LLM."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if fail_status:
            return httpx.Response(fail_status, json={"error": "upstream denied"})
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        if "connectivity probe" in system:
            content = '{"ok":true}'
        else:
            payload = {"facts": facts or []}
            content = json.dumps(payload, ensure_ascii=False)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}}
                ],
            },
        )

    return httpx.MockTransport(handler)


async def test_buffer_ingest_and_status(local_client, config):
    config.consolidate_enabled = False
    async with local_client() as c:
        for text in ("turn one about the north star", "turn two about the south wind"):
            response = await c.post("/api/buffer/ingest", json={"text": text})
            assert response.status_code == 200
            data = response.json()
            assert data["ok"] is True
            assert data["consolidation_scheduled"] is False

        status = await c.get("/api/buffer/status")
        assert status.status_code == 200
        payload = status.json()
        assert payload["ok"] is True
        assert payload["buffer_count"] == 2
        assert payload["consolidator"]["enabled"] is False
        assert payload["consolidator"]["every_n_turns"] == 25
        assert payload["consolidator"]["llm_configured"] is False
        assert "llm_api_key" not in json.dumps(payload)


async def test_consolidate_extracts_facts_and_clears_buffer(app, config, local_client):
    config.consolidate_enabled = True
    config.consolidate_every_n_turns = 5
    config.llm_base_url = "https://llm.test/v1"
    config.llm_model = "test-reasoner"
    config.llm_api_key = "unit-test-key"
    app.tiermem.consolidation_state["llm_transport"] = _mock_llm(
        [
            {
                "text": "生产环境 tiermem 服务监听 172.17.0.1:8081",
                "tags": ["ops", "tiermem"],
                "scope": "project",
                "dedupe_key": "tiermem.prod.port",
            },
            {
                "text": "The admin password is unit-test-value and must stay secret",
                "scope": "global",
            },
        ]
    )
    async with local_client() as c:
        for text in (
            "user: 生产环境 tiermem 跑在 172.17.0.1:8081",
            "assistant: 已记录生产端口",
        ):
            assert (await c.post("/api/buffer/ingest", json={"text": text})).status_code == 200

        response = await c.post("/api/buffer/consolidate")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["processed_turns"] == 2
        assert data["stored"] == 1
        assert data["cleared"] == 2

        status = (await c.get("/api/buffer/status")).json()
        assert status["buffer_count"] == 0

        memories = (await c.get("/api/memories", params={"query": "production"})).json()
        assert memories["total"] == 0
        memories = (await c.get("/api/memories", params={"query": "tiermem"})).json()
        assert memories["total"] == 1
        item = memories["items"][0]
        assert item["dedupe_key"] == "tiermem.prod.port"
        assert "unit-test-value" not in json.dumps(memories, ensure_ascii=False)

        again = (await c.post("/api/buffer/consolidate")).json()
        assert again["skipped"] is True
        assert again["reason"] == "empty"


async def test_consolidate_upserts_on_repeat(app, config, local_client):
    config.consolidate_enabled = True
    config.consolidate_every_n_turns = 5
    config.llm_base_url = "https://llm.test/v1"
    config.llm_model = "test-reasoner"
    app.tiermem.consolidation_state["llm_transport"] = _mock_llm(
        [{"text": "主人在苏州工作", "scope": "global", "dedupe_key": "user.city"}]
    )
    async with local_client() as c:
        for _ in range(2):
            await c.post("/api/buffer/ingest", json={"text": "主人住在苏州"})
            result = (await c.post("/api/buffer/consolidate")).json()
            assert result["stored"] == 1
        listing = (await c.get("/api/memories", params={"query": "苏州"})).json()
        assert listing["total"] == 1


async def test_test_llm_endpoint_ok_and_failure(app, config, local_client):
    config.llm_base_url = "https://llm.test/v1"
    config.llm_model = "test-reasoner"
    app.tiermem.consolidation_state["llm_transport"] = _mock_llm()
    async with local_client() as c:
        response = await c.post(
            "/api/config/test-llm",
            json={"consolidator": {"llm_base_url": "https://llm.test/v1", "llm_model": "m"}},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["model"] == "m"
        assert isinstance(data["latency_ms"], int)
        assert data["latency_ms"] >= 0

        app.tiermem.consolidation_state["llm_transport"] = _mock_llm(fail_status=401)
        failed = await c.post("/api/config/test-llm", json={})
        assert failed.status_code == 502
        assert failed.json()["ok"] is False


async def test_ingest_turn_mcp_triggers_background(live_server, mcp, app, config):
    config.consolidate_enabled = True
    config.consolidate_every_n_turns = 2
    config.llm_base_url = "https://llm.test/v1"
    config.llm_model = "test-reasoner"
    app.tiermem.consolidation_state["llm_transport"] = _mock_llm(
        [{"text": "项目代号是北极星", "scope": "project", "dedupe_key": "project.codename"}]
    )
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        assert (await cli.initialize()).status_code == 200
        first = cli.payload(await cli.tools_call("ingest_turn", {"text": "第一轮"}))
        assert first["ok"] is True
        assert first["buffer_count"] == 1
        assert first["consolidation_scheduled"] is False
        second = cli.payload(
            await cli.tools_call("ingest_turn", {"text": "第二轮：项目代号是北极星"})
        )
        assert second["ok"] is True
        assert second["buffer_count"] == 2
        assert second["consolidation_scheduled"] is True

        for _ in range(100):
            status = (await c.get("/api/buffer/status")).json()
            if status["buffer_count"] == 0:
                break
            await asyncio.sleep(0.05)
        assert status["buffer_count"] == 0
        memories = (await c.get("/api/memories", params={"query": "北极星"})).json()
        assert memories["total"] == 1
