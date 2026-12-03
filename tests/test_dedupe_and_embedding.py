"""Anti-rot dedupe/upsert, embedding probe and Simplified Chinese UI."""
from __future__ import annotations


# --------------------------------------------------------------------- dedupe
def test_engine_dedupes_identical_same_scope(engine):
    first = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="agent",
        text="生产环境 tiermem 监听 172.17.0.1:8081",
    )
    second = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="agent",
        text="生产环境 tiermem 监听 172.17.0.1:8081",
    )
    assert first["action"] == "inserted"
    assert second["action"] == "updated"
    assert first["id"] == second["id"]
    assert engine.stats("t")["total"] == 1


def test_engine_dedupes_near_exact_whitespace(engine):
    first = engine.remember(
        tenant_id="t", scope="global", text="数据库路径是 /data/apps/tiermem/data"
    )
    second = engine.remember(
        tenant_id="t", scope="global", text="  数据库路径是 /data/apps/tiermem/data。 "
    )
    assert first["id"] == second["id"]
    assert second["action"] == "updated"
    assert engine.stats("t")["total"] == 1


def test_dedupe_key_upserts_content_in_place(engine):
    first = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="project",
        text="服务端口：8081", dedupe_key="tiermem.port",
    )
    second = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="project",
        text="服务端口：8082", dedupe_key="tiermem.port",
    )
    assert first["id"] == second["id"]
    assert second["action"] == "updated"
    item = engine.get(first["id"], tenant_id="t")
    assert item["text"] == "服务端口：8082"
    assert item["dedupe_key"] == "tiermem.port"
    assert engine.stats("t")["total"] == 1


def test_dedupe_is_partitioned_by_scope(engine):
    engine.remember(tenant_id="t", project_id="p", agent_id="a", scope="global",
                    text="同一条事实", dedupe_key="same")
    engine.remember(tenant_id="t", project_id="p", agent_id="a", scope="agent",
                    text="同一条事实", dedupe_key="same")
    assert engine.stats("t")["total"] == 2


def test_dedupe_does_not_merge_unrelated_text(engine):
    engine.remember(tenant_id="t", scope="global", text="端口 8081 是生产服务")
    engine.remember(tenant_id="t", scope="global", text="完全不同的一段无关记忆")
    assert engine.stats("t")["total"] == 2


def test_add_remains_append_only_for_legacy_callers(engine):
    first = engine.add(tenant_id="t", scope="global", text="legacy append")
    second = engine.add(tenant_id="t", scope="global", text="legacy append")
    assert first != second
    assert engine.stats("t")["total"] == 2


async def test_http_remember_dedupes(local_client):
    async with local_client() as c:
        body = {
            "text": "接口去重：生产端口 8081",
            "scope": "project",
            "project": "p",
            "agent": "a",
            "dedupe_key": "api.port",
        }
        first = await c.post("/api/memories", json=body)
        assert first.status_code == 200
        assert first.json()["action"] == "inserted"
        record_id = first.json()["id"]

        body["text"] = "接口去重：生产端口 8082"
        second = await c.post("/api/memories", json=body)
        assert second.status_code == 200
        assert second.json()["action"] == "updated"
        assert second.json()["id"] == record_id

        listing = await c.get("/api/memories", params={"query": "接口去重", "project": "p", "agent": "a"})
        data = listing.json()
        assert data["total"] == 1
        assert data["items"][0]["text"].endswith("8082")


# ------------------------------------------------------------- test-embedding
async def test_embedding_probe_without_config(local_client):
    async with local_client() as c:
        response = await c.post("/api/config/test-embedding", json={})
        assert response.status_code == 400
        data = response.json()
        assert data["ok"] is False
        assert "Base URL" in data["error"]


async def test_embedding_probe_success_and_input_override(local_client, monkeypatch):
    import tiermem.server as server_mod

    captured: dict = {}

    async def fake_probe(**kwargs):
        captured.update(kwargs)
        return {"ok": True, "dim": 1024, "latency_ms": 12.3, "model": kwargs["model"]}

    monkeypatch.setattr(server_mod, "probe_embedding", fake_probe)

    async with local_client() as c:
        response = await c.post(
            "/api/config/test-embedding",
            json={"embedding": {
                "base_url": "https://embed.example/v1",
                "model": "bge-m3",
                "dim": 1024,
                "timeout": 9,
            }},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["dim"] == 1024
        assert data["latency_ms"] == 12.3
        assert captured["base_url"] == "https://embed.example/v1"
        assert captured["timeout"] == 9.0


async def test_embedding_probe_requires_bearer_remotely(remote_client):
    async with remote_client() as c:
        response = await c.post("/api/config/test-embedding", json={})
        assert response.status_code == 401


# --------------------------------------------------------------- Chinese UI
async def test_ui_is_simplified_chinese(local_client):
    async with local_client() as c:
        response = await c.get("/")
        assert response.status_code == 200
        body = response.text
        assert 'lang="zh-CN"' in body
        for text in (
            "记忆列表", "刷新", "下载数据库", "设置", "搜索",
            "测试 Embedding 连通", "保存设置", "半衰期",
            "默认作用域", "默认项目", "访问令牌", "客户端 MCP 配置",
            "记忆内容", "保存记忆",
        ):
            assert text in body
        assert "Antigravity" in body
        assert "Memories" not in body
        assert "Save settings" not in body
