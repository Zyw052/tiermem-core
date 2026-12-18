"""TierMem v2.2 hardening: trusted proxies, cookie security, rate limiter memory,
startup warnings, vector fallback, thread offload and shared HTTP clients."""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from tiermem import web_auth
from tiermem.compiler import aclose_rerank_clients, compile_context
from tiermem.config import Config
from tiermem.embedding import EmbeddingClient
from tiermem.server import create_app

_PASSWORD = "test-password-placeholder"
_SECRET = "test-signing-secret-0123456789abcdef"


class _DirectClient:
    """Minimal ASGI client with explicit scheme and peer host."""

    def __init__(
        self,
        app,
        *,
        scheme: str = "http",
        host: str = "203.0.113.10",
    ) -> None:
        self.app = app
        self.scheme = scheme
        self.host = host
        self.client: httpx.AsyncClient | None = None

    async def __aenter__(self):
        transport = httpx.ASGITransport(app=self.app, client=(self.host, 51234))
        self.client = httpx.AsyncClient(
            transport=transport,
            base_url=f"{self.scheme}://testserver",
            timeout=15.0,
        )
        await self.client.__aenter__()
        return self.client

    async def __aexit__(self, *exc):
        assert self.client is not None
        await self.client.__aexit__(*exc)


def _configure_web_auth(config) -> None:
    config.web_auth_username = "testadmin"
    config.web_auth_password = _PASSWORD
    config.web_auth_secret = _SECRET


def _cookie_secure_flag(response) -> bool:
    cookie = response.headers.get("set-cookie", "")
    attrs = [part.strip() for part in cookie.split(";")]
    return "Secure" in attrs


# ------------------------------------------------------------ trusted proxies
def test_client_ip_trusted_proxy_and_spoof_rules():
    headers = {
        "x-forwarded-for": "198.51.100.7, 203.0.113.1",
        "x-real-ip": "198.51.100.8",
    }
    # Untrusted peer: forwarded headers are ignored completely.
    assert web_auth.client_ip(headers, "203.0.113.10") == "203.0.113.10"
    # Trusted loopback peer (default) may use real-ip / forwarded-for.
    assert web_auth.client_ip(headers, "127.0.0.1") == "198.51.100.8"
    forwarded_only = {"x-forwarded-for": "198.51.100.7, 203.0.113.1"}
    assert web_auth.client_ip(forwarded_only, "127.0.0.1") == "198.51.100.7"
    # IPv6 loopback is trusted by default.
    assert web_auth.client_ip(forwarded_only, "::1") == "198.51.100.7"
    # Explicit CIDR trust.
    assert (
        web_auth.client_ip(
            forwarded_only, "203.0.113.5", trusted_proxies="203.0.113.0/24"
        )
        == "198.51.100.7"
    )
    # Disabled trust via empty / none always returns the peer.
    assert (
        web_auth.client_ip(forwarded_only, "127.0.0.1", trusted_proxies="")
        == "127.0.0.1"
    )
    assert (
        web_auth.client_ip(forwarded_only, "127.0.0.1", trusted_proxies="none")
        == "127.0.0.1"
    )


async def test_spoofed_forwarded_for_cannot_bypass_login_rate_limit(
    app, config, remote_client
):
    _configure_web_auth(config)
    async with remote_client() as c:
        for index in range(10):
            response = await c.post(
                "/api/web-auth/login",
                headers={
                    "X-Forwarded-For": f"198.51.100.{index}",
                    "X-Real-IP": f"198.51.100.{index}",
                },
                json={
                    "username": "testadmin",
                    "password": "wrong-password",
                    "remember": False,
                },
            )
            assert response.status_code == 401
        blocked = await c.post(
            "/api/web-auth/login",
            headers={"X-Forwarded-For": "198.51.100.250"},
            json={
                "username": "testadmin",
                "password": _PASSWORD,
                "remember": False,
            },
        )
        assert blocked.status_code == 429
        assert int(blocked.headers.get("retry-after", "0")) > 0


async def test_trusted_proxy_forwarded_for_isolation(
    app, config, local_client
):
    _configure_web_auth(config)
    async with local_client() as c:
        for _ in range(10):
            response = await c.post(
                "/api/web-auth/login",
                headers={"X-Forwarded-For": "198.51.100.1"},
                json={
                    "username": "testadmin",
                    "password": "wrong-password",
                    "remember": False,
                },
            )
            assert response.status_code == 401
        blocked = await c.post(
            "/api/web-auth/login",
            headers={"X-Forwarded-For": "198.51.100.1"},
            json={
                "username": "testadmin",
                "password": _PASSWORD,
                "remember": False,
            },
        )
        assert blocked.status_code == 429
        other = await c.post(
            "/api/web-auth/login",
            headers={"X-Forwarded-For": "198.51.100.2"},
            json={
                "username": "testadmin",
                "password": _PASSWORD,
                "remember": False,
            },
        )
        assert other.status_code == 200


def test_login_rate_limiter_bounds_memory_and_prunes_expired(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(web_auth.time, "time", lambda: now[0])
    limiter = web_auth.LoginRateLimiter(
        max_failures=3, window_seconds=60, max_tracked_ips=5
    )
    for index in range(20):
        limiter.record_failure(f"198.51.100.{index}")
    assert len(limiter._failures) <= 5
    assert "198.51.100.19" in limiter._failures
    assert "198.51.100.0" not in limiter._failures
    now[0] += 61.0
    assert limiter.retry_after("198.51.100.19") == 0
    assert len(limiter._failures) == 0


# --------------------------------------------------------- dynamic cookie flag
async def test_cookie_secure_dynamic_http_vs_https_and_trusted_proxy(
    app, config
):
    _configure_web_auth(config)
    body = {
        "username": "testadmin",
        "password": _PASSWORD,
        "remember": False,
    }
    async with _DirectClient(app, scheme="http", host="203.0.113.10") as c:
        response = await c.post("/api/web-auth/login", json=body)
        assert response.status_code == 200
        assert _cookie_secure_flag(response) is False
        spoofed = await c.post(
            "/api/web-auth/login",
            headers={"X-Forwarded-Proto": "https"},
            json=body,
        )
        assert spoofed.status_code == 200
        assert _cookie_secure_flag(spoofed) is False

    async with _DirectClient(app, scheme="https", host="203.0.113.10") as c:
        response = await c.post("/api/web-auth/login", json=body)
        assert response.status_code == 200
        assert _cookie_secure_flag(response) is True

    async with _DirectClient(app, scheme="http", host="127.0.0.1") as c:
        response = await c.post(
            "/api/web-auth/login",
            headers={"X-Forwarded-Proto": "https"},
            json=body,
        )
        assert response.status_code == 200
        assert _cookie_secure_flag(response) is True
        logout = await c.post(
            "/api/web-auth/logout",
            headers={"X-Forwarded-Proto": "https"},
        )
        assert _cookie_secure_flag(logout) is True

    config.cookie_secure = "true"
    async with _DirectClient(app, scheme="http", host="203.0.113.10") as c:
        response = await c.post("/api/web-auth/login", json=body)
        assert _cookie_secure_flag(response) is True

    config.cookie_secure = "false"
    async with _DirectClient(app, scheme="https", host="203.0.113.10") as c:
        response = await c.post("/api/web-auth/login", json=body)
        assert _cookie_secure_flag(response) is False
        logout = await c.post("/api/web-auth/logout")
        assert _cookie_secure_flag(logout) is False


def test_config_parses_proxy_and_cookie_env(tmp_path):
    root = tmp_path / "repo"
    cfg = Config.load(
        root=root,
        data_dir=tmp_path / "data",
        env={
            "TIERMEM_TRUSTED_PROXIES": "203.0.113.0/24, ::1",
            "TIERMEM_COOKIE_SECURE": "true",
        },
    )
    assert cfg.trusted_proxies == "203.0.113.0/24,::1"
    assert cfg.cookie_secure == "true"
    cfg_off = Config.load(
        root=root,
        data_dir=tmp_path / "data2",
        env={
            "TIERMEM_TRUSTED_PROXIES": "none",
            "TIERMEM_COOKIE_SECURE": "false",
        },
    )
    assert cfg_off.trusted_proxies == ""
    assert cfg_off.cookie_secure == "false"
    cfg_default = Config.load(
        root=root, data_dir=tmp_path / "data3", env={}
    )
    assert cfg_default.trusted_proxies == "127.0.0.1,::1"
    assert cfg_default.cookie_secure == "auto"


# ------------------------------------------------------------ startup warning
def test_non_loopback_host_with_allow_localhost_emits_warning(
    tmp_path, caplog
):
    root = tmp_path / "repo"
    cfg = Config.load(
        root=root, data_dir=tmp_path / "data", env={}
    )
    cfg.host = "0.0.0.0"
    cfg.allow_localhost = True
    with caplog.at_level(logging.WARNING, logger="tiermem.auth"):
        application = create_app(cfg)
    try:
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "SECURITY WARNING" in message and "non-loopback" in message
            for message in messages
        )
    finally:
        application.tiermem.shutdown()

    caplog.clear()
    cfg_loop = Config.load(
        root=root, data_dir=tmp_path / "data_loop", env={}
    )
    cfg_loop.host = "127.0.0.1"
    cfg_loop.allow_localhost = True
    with caplog.at_level(logging.WARNING, logger="tiermem.auth"):
        application_loop = create_app(cfg_loop)
    try:
        messages = [record.getMessage() for record in caplog.records]
        assert not any("SECURITY WARNING" in message for message in messages)
    finally:
        application_loop.tiermem.shutdown()

    caplog.clear()
    cfg_safe = Config.load(
        root=root, data_dir=tmp_path / "data_safe", env={}
    )
    cfg_safe.host = "0.0.0.0"
    cfg_safe.allow_localhost = False
    with caplog.at_level(logging.WARNING, logger="tiermem.auth"):
        application_safe = create_app(cfg_safe)
    try:
        messages = [record.getMessage() for record in caplog.records]
        assert not any("SECURITY WARNING" in message for message in messages)
    finally:
        application_safe.tiermem.shutdown()


# ------------------------------------------------------------- vector fallback
def test_vector_fallback_recall_when_lexical_returns_zero(engine):
    target = engine.remember(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        text="semantic target alpha",
        embedding=[1.0, 0.0, 0.0],
        tags="semantic",
    )
    other_tenant = engine.remember(
        tenant_id="other",
        project_id="p",
        agent_id="a",
        scope="agent",
        text="semantic target alpha other tenant",
        embedding=[1.0, 0.0, 0.0],
    )
    other_project = engine.remember(
        tenant_id="t",
        project_id="p2",
        agent_id="a",
        scope="agent",
        text="semantic target alpha other project",
        embedding=[1.0, 0.0, 0.0],
    )
    engine.remember(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        text="semantic target alpha without embedding",
    )
    detailed = engine.search_detailed(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        query="zzzz-unmatched-lexical-query",
        limit=5,
        query_vector=[1.0, 0.0, 0.0],
        mutate=False,
    )
    assert detailed["vector_fallback"] is True
    ids = [hit["id"] for hit in detailed["hits"]]
    assert target["id"] in ids
    assert other_tenant["id"] not in ids
    assert other_project["id"] not in ids
    assert len(ids) == 1
    assert detailed["hits"][0]["score_breakdown"]["cos"] > 0.9


def test_vector_fallback_skips_historical_and_fails_open(engine):
    old = engine.remember(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        text="historical semantic row",
        embedding=[1.0, 0.0],
    )
    with engine._lock, engine._conn:
        engine._conn.execute(
            "UPDATE memory SET valid_until=? WHERE id=?",
            (time.time(), old["id"]),
        )
    engine.remember(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        text="plain row without embedding",
    )
    detailed = engine.search_detailed(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        query="zzzz-unmatched-lexical-query",
        limit=5,
        query_vector=[1.0, 0.0],
        mutate=False,
    )
    assert detailed["vector_fallback"] is True
    assert detailed["hits"] == []
    # Missing query vector stays fail-open and never errors.
    no_vec = engine.search_detailed(
        tenant_id="t",
        project_id="p",
        agent_id="a",
        scope="agent",
        query="zzzz-unmatched-lexical-query",
        limit=5,
        query_vector=[],
        mutate=False,
    )
    assert no_vec["hits"] == []
    assert no_vec["vector_fallback"] is False


async def test_compiler_vector_fallback_keeps_guardrails_pinned(engine):
    engine.add_guardrail(
        tenant_id="default", rule="G-vector keep pinned", severity="hard"
    )
    engine.remember(
        tenant_id="default",
        project_id="proj",
        scope="project",
        text="vector only memory",
        embedding=[1.0, 0.0, 0.0],
    )

    class FixedEmbedder:
        available = True

        async def embed_one(self, text):
            return [1.0, 0.0, 0.0]

    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="zzzz-unmatched-lexical-query",
        embedder=FixedEmbedder(),
    )
    assert result["pack_text"].splitlines()[0].startswith("Guardrail[hard]")
    assert any(m["text"] == "vector only memory" for m in result["memories"])


# ------------------------------------------------------- to_thread concurrency
async def test_concurrent_to_thread_engine_operations_are_thread_safe(engine):
    def write(index: int):
        return engine.remember(
            tenant_id="t",
            scope="global",
            text=f"concurrent thread memory {index}",
            dedupe_key=f"concurrent-{index}",
            dedupe=False,
        )

    def read(_index: int):
        return engine.search_detailed(
            tenant_id="t",
            scope="global",
            query="concurrent",
            limit=5,
            mutate=False,
        )

    results = await asyncio.gather(
        *[asyncio.to_thread(write, index) for index in range(12)],
        *[asyncio.to_thread(read, index) for index in range(8)],
        *[asyncio.to_thread(engine.stats, "t") for _ in range(4)],
    )
    writes = results[:12]
    assert all(item["action"] in {"inserted", "updated"} for item in writes)
    assert engine.stats("t")["total"] == 12


async def test_backup_and_gc_are_offloaded_and_do_not_block_healthz(
    app, local_client, monkeypatch
):
    engine = app.tiermem.engine

    def slow_backup(target):
        time.sleep(0.35)
        with open(target, "wb") as handle:
            handle.write(b"backup-placeholder")
        return target

    def slow_gc(dry_run: bool = False, tenant_id: str | None = None):
        time.sleep(0.35)
        return {
            "dry_run": bool(dry_run),
            "tenant_id": tenant_id,
            "expired_ttl": 0,
            "expired": 0,
            "ttl_expired": 0,
            "expired_ttl_ids": [],
            "expired_ids": [],
            "archived": 0,
            "archived_ids": [],
            "now": time.time(),
        }

    monkeypatch.setattr(engine, "backup_to", slow_backup)
    monkeypatch.setattr(engine, "gc", slow_gc)

    async with local_client() as backup_client, local_client() as health_client:
        backup_task = asyncio.create_task(backup_client.get("/api/backup"))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        health = await health_client.get("/healthz")
        health_elapsed = time.monotonic() - started
        backup_response = await backup_task
        assert health.status_code == 200
        assert health_elapsed < 0.2
        assert backup_response.status_code == 200

        gc_task = asyncio.create_task(
            backup_client.post("/api/gc", json={"dry_run": True})
        )
        await asyncio.sleep(0.05)
        started = time.monotonic()
        health = await health_client.get("/healthz")
        health_elapsed = time.monotonic() - started
        gc_response = await gc_task
        assert health.status_code == 200
        assert health_elapsed < 0.2
        assert gc_response.status_code == 200


async def test_recall_is_offloaded_and_does_not_block_healthz(
    app, local_client, monkeypatch
):
    engine = app.tiermem.engine
    original = engine.search_detailed

    def slow_search(**kwargs):
        time.sleep(0.35)
        return original(**kwargs)

    monkeypatch.setattr(engine, "search_detailed", slow_search)
    async with local_client() as recall_client, local_client() as health_client:
        recall_task = asyncio.create_task(
            recall_client.post("/api/recall", json={"query": "anything"})
        )
        await asyncio.sleep(0.05)
        started = time.monotonic()
        health = await health_client.get("/healthz")
        health_elapsed = time.monotonic() - started
        recall_response = await recall_task
        assert health.status_code == 200
        assert health_elapsed < 0.2
        assert recall_response.status_code == 200


# --------------------------------------------------- shared httpx client pools
async def test_embedding_client_reuses_and_closes_shared_client():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(
            200, json={"data": [{"embedding": [0.5, 0.25]}]}
        )

    client = EmbeddingClient(
        base_url="https://embed.invalid/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    first = await client.embed(["hello"])
    assert first == [[0.5, 0.25]]
    shared = client._client
    assert shared is not None and not shared.is_closed
    second = await client.embed(["world"])
    assert second == [[0.5, 0.25]]
    assert client._client is shared
    assert len(calls) == 2

    await client.aclose()
    assert client._client is None
    assert shared.is_closed

    third = await client.embed(["again"])
    assert third == [[0.5, 0.25]]
    assert client._client is not None
    assert client._client is not shared
    await client.aclose()


def test_embedding_client_guards_switched_event_loop():
    def handler(request):
        return httpx.Response(
            200, json={"data": [{"embedding": [0.1, 0.2]}]}
        )

    client = EmbeddingClient(
        base_url="https://embed.invalid/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )

    async def first_loop():
        vectors = await client.embed(["one"])
        return vectors, client._client

    async def second_loop():
        vectors = await client.embed(["two"])
        return vectors, client._client

    first_vectors, first_client = asyncio.run(first_loop())
    assert first_vectors == [[0.1, 0.2]]
    assert first_client is not None
    second_vectors, second_client = asyncio.run(second_loop())
    assert second_vectors == [[0.1, 0.2]]
    assert second_client is not None
    assert second_client is not first_client
    asyncio.run(client.aclose())


async def test_compiler_rerank_client_reuse_and_close(engine):
    engine.remember(
        tenant_id="default",
        project_id="proj",
        scope="project",
        text="Memory alpha preference dark mode",
        tags=["preference"],
    )
    calls = []

    async def handler(request):
        calls.append(request)
        return httpx.Response(
            200, json={"results": [{"index": 0, "relevance_score": 1.0}]}
        )

    transport = httpx.MockTransport(handler)

    async def run_once():
        return await compile_context(
            engine,
            tenant_id="default",
            project_id="proj",
            prompt="dark mode",
            rerank_base_url="https://rerank.invalid/v1",
            rerank_model="m",
            rerank_transport=transport,
        )

    first = await run_once()
    assert first["rerank_used"] is True
    import tiermem.compiler as compiler_module

    first_client = compiler_module._RERANK_CLIENTS[id(transport)][2]
    second = await run_once()
    assert second["rerank_used"] is True
    assert compiler_module._RERANK_CLIENTS[id(transport)][2] is first_client
    assert len(calls) == 2

    await aclose_rerank_clients()
    assert first_client.is_closed
    third = await run_once()
    assert third["rerank_used"] is True
    third_client = compiler_module._RERANK_CLIENTS[id(transport)][2]
    assert third_client is not first_client
    assert not third_client.is_closed
    await aclose_rerank_clients()


async def test_lifespan_shutdown_closes_shared_clients(app):
    embedder = app.tiermem.embedder
    embedder.base_url = "https://embed.invalid/v1"
    embedder.transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"data": [{"embedding": [1.0, 2.0]}]}
        )
    )
    await embedder.embed(["probe"])
    embedder_client = embedder._client
    assert embedder_client is not None and not embedder_client.is_closed

    import tiermem.compiler as compiler_module

    rerank_client = await compiler_module._get_rerank_client(None)
    assert not rerank_client.is_closed

    inner_app = app.tiermem.inner_app
    async with inner_app.router.lifespan_context(inner_app):
        pass

    assert embedder_client.is_closed
    assert rerank_client.is_closed
