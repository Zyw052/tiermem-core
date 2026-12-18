"""Tests for Option C dual-layer memory (write gate + context compiler)."""
from __future__ import annotations

import asyncio
import json
import time

import httpx

from tiermem import write_gate
from tiermem.compiler import RerankCircuitBreaker, compile_context
from tiermem.config import Config

# --------------------------------------------------------------- write gate
_SECRET_PREFIX = "s" + "k-"


def test_write_gate_rejects_secrets():
    for text in (
        "api_key=" + _SECRET_PREFIX + "dummy0000000000000000",
        "这里有一个令牌：" + _SECRET_PREFIX + "dummy1111111111111111",
        "password=dummyplaceholder000",
        "Authorization: Bearer eyJdummy00000000.eyJdummy00000000.signature000",
    ):
        result = write_gate.deterministic_decide(text)
        assert result["decision"] == write_gate.REJECT, text
        assert result["reason"] == "secret_or_credential"
        assert _SECRET_PREFIX not in result["sanitized_preview"]
        assert "dummyplaceholder000" not in result["sanitized_preview"]


def test_write_gate_rejects_chatter_and_transient_state():
    for text in (
        "你好",
        "好的",
        "当前余额 12.5 元",
        "正在检查测试日志...",
        "临时验证码 889922",
        "[+2s] INFO checking service",
        "TODO: finish this later",
    ):
        result = write_gate.deterministic_decide(text)
        assert result["decision"] == write_gate.REJECT, text
        assert result["reason"].startswith("ephemeral_")


def test_write_gate_accepts_durable_and_routes_borderline():
    accepted = write_gate.deterministic_decide(
        "Guardrail[hard]: 严禁单测回调触达微信网关"
    )
    assert accepted["decision"] == write_gate.ACCEPT
    assert accepted["reason"] == "durable_fact"
    assert 0.0 < accepted["confidence"] <= 1.0

    accepted2 = write_gate.deterministic_decide("TierMem uses SQLite WAL mode for storage")
    assert accepted2["decision"] == write_gate.ACCEPT

    borderline = write_gate.deterministic_decide("可能以后会迁移到 Postgres")
    assert borderline["decision"] == write_gate.CANDIDATE
    assert "borderline" in borderline["reason"] or "low_confidence" in borderline["reason"]
    assert write_gate.route_for(borderline["decision"]) == "propose_memory"


async def test_write_gate_endpoint_and_llm_fail_open(app, config, local_client):
    async with local_client() as c:
        hidden = _SECRET_PREFIX + "dummy2222222222222222"
        secret_resp = await c.post("/api/write-gate", json={"text": f"key={hidden}"})
        assert secret_resp.status_code == 200
        secret_data = secret_resp.json()
        assert secret_data["decision"] == "reject"
        assert hidden not in json.dumps(secret_data)
        assert "sanitized_preview" in secret_data

        chatter = (await c.post("/api/write-gate", json={"text": "当前余额 3.2 元"})).json()
        assert chatter["decision"] == "reject"

        durable = (
            await c.post(
                "/api/write-gate",
                json={"text": "TierMem must keep guardrails in the context pack", "use_llm": False},
            )
        ).json()
        assert durable["decision"] == "accept"
        assert durable["routed_to"] == "remember"

        candidate = (
            await c.post("/api/write-gate", json={"text": "也许我们应该以后切换到 MySQL"})
        ).json()
        assert candidate["decision"] == "candidate"
        assert candidate["routed_to"] == "propose_memory"

        # Failed LLM refinement must fail open to the deterministic decision.
        config.write_gate_llm_base_url = "https://llm.invalid/v1"
        config.write_gate_llm_model = "test-judge"

        async def broken(request):
            return httpx.Response(503, json={"error": "down"})

        app.tiermem.consolidation_state["write_gate_transport"] = httpx.MockTransport(broken)
        fallback = (
            await c.post(
                "/api/write-gate",
                json={"text": "Guardrail[hard]: never git push without approval"},
            )
        ).json()
        assert fallback["decision"] == "accept"
        assert fallback["llm_used"] is False
        assert fallback["llm_error"]


async def test_remember_gate_routes_candidate_without_live_write(
    live_server, mcp, config, local_client
):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        assert (await cli.initialize()).status_code == 200

        rejected = cli.payload(
            await cli.tools_call("remember", {"text": "你好", "gate": True})
        )
        assert rejected["ok"] is False
        assert "write_gate rejected" in rejected["error"]

        secret = cli.payload(
            await cli.tools_call("remember", {"text": "token=" + _SECRET_PREFIX + "dummy3333333333333333", "gate": True})
        )
        assert secret["ok"] is False

        borderline = cli.payload(
            await cli.tools_call("remember", {"text": "可能以后会迁移到 Postgres", "gate": True})
        )
        assert borderline["ok"] is True
        assert borderline["action"] == "candidate"
        assert borderline["candidate_id"]

        accepted = cli.payload(
            await cli.tools_call(
                "remember",
                {"text": "TierMem must keep guardrail rules pinned first", "gate": True},
            )
        )
        assert accepted["ok"] is True
        assert accepted["action"] == "inserted"
        assert accepted["write_gate"]["decision"] == "accept"

    async with local_client() as c:
        memories = (await c.get("/api/memories")).json()
        texts = [item["text"] for item in memories["items"]]
        assert not any("Postgres" in t for t in texts)
        assert any("guardrail rules pinned" in t for t in texts)
        candidates = (await c.get("/api/candidates")).json()
        assert candidates["total"] == 1
        assert "Postgres" in candidates["candidates"][0]["proposal"]["text"]


async def test_consolidation_routes_borderline_to_candidates(app, config, local_client):
    config.consolidate_enabled = True
    config.consolidate_every_n_turns = 1
    config.llm_base_url = "https://llm.invalid/v1"
    config.llm_model = "test-reasoner"

    async def handler(request):
        content = json.dumps({
            "facts": [
                {"text": "TierMem 使用 SQLite WAL 模式", "scope": "global", "tags": ["architecture"]},
                {"text": "可能以后会迁移到 Postgres", "scope": "global"},
                {"text": "api_key=" + _SECRET_PREFIX + "dummy0000000000000000", "scope": "global"},
            ]
        })
        return httpx.Response(200, json={
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]
        })

    app.tiermem.consolidation_state["llm_transport"] = httpx.MockTransport(handler)
    async with local_client() as c:
        await c.post("/api/buffer/ingest", json={"text": "对话内容"})
        result = (await c.post("/api/buffer/consolidate")).json()
        assert result["ok"] is True
        assert result["stored"] == 1
        assert result["proposed"] == 1
        memories = (await c.get("/api/memories")).json()
        assert memories["total"] == 1
        assert "SQLite" in memories["items"][0]["text"]
        candidates = (await c.get("/api/candidates")).json()
        assert candidates["total"] == 1
        assert "Postgres" in candidates["candidates"][0]["proposal"]["text"]


# ---------------------------------------------------------------- compiler
def _setup_project(engine, tenant="default", project="proj"):
    engine.add_guardrail(
        tenant_id=tenant, rule="G1 global never delete data", severity="hard"
    )
    engine.add_guardrail(
        tenant_id=tenant, rule="G2 project use pushhub", project=project, severity="hard"
    )
    engine.remember(
        tenant_id=tenant,
        project_id=project,
        scope="project",
        text="Memory alpha preference dark mode",
        tags=["preference"],
        agent_id="",
    )
    engine.remember(
        tenant_id=tenant,
        project_id=project,
        scope="project",
        text="Memory beta decision use sqlite",
        tags=["decision"],
        agent_id="",
    )


async def test_compiler_pins_guardrails_first_never_truncated(engine):
    _setup_project(engine)
    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="memory preference decision",
        max_lines=2,
        max_chars=900,
    )
    assert result["mode"] == "compiled"
    lines = result["pack_text"].splitlines()
    assert any("G1 global" in line for line in lines)
    assert any("G2 project" in line for line in lines)
    guardrail_lines = [ln for ln in lines if ln.startswith("Guardrail[")]
    assert len(guardrail_lines) == 2
    assert lines[:2] == guardrail_lines
    assert all(not ln.startswith("Memory") for ln in lines[:2])
    assert result["latency_ms"] < 1500
    assert "stage_latency_ms" in result


async def test_compiler_unbound_cwd_skips_default_project_memories(engine):
    engine.remember(
        tenant_id="default",
        project_id="default",
        scope="project",
        text="noise default project memory",
        agent_id="",
    )
    engine.add_guardrail(tenant_id="default", rule="G global keep", severity="hard")
    result = await compile_context(
        engine,
        tenant_id="default",
        cwd="/tmp/unbound",
        project_id="",
        prompt="noise",
    )
    assert result["mode"] == "compiled"
    assert result["memories"] == []
    assert "noise default project memory" not in result["pack_text"]
    assert result["pack_text"].startswith("Guardrail[hard]: G global keep")


async def test_compiler_unbound_recalls_global_and_hinted_entity_memories(engine):
    engine.remember(
        tenant_id="default",
        project_id="default",
        scope="project",
        text="noise default project memory",
        agent_id="",
    )
    engine.remember(
        tenant_id="default",
        project_id="other",
        scope="global",
        text="Global decision: sqlite wal for us1 workloads",
        tags=["decision"],
        dedupe_key="global-us1-decision",
    )
    engine.remember(
        tenant_id="default",
        project_id="other",
        scope="project",
        text="us-1 project is read-only for audits",
        entity="us-1",
        attr="policy",
        val="read-only",
        source_ref="doc:us1",
    )
    engine.add_guardrail(tenant_id="default", rule="G global keep", severity="hard")
    engine.add_guardrail(
        tenant_id="default", rule="G us-1 do not touch production", project="us-1", severity="hard"
    )
    result = await compile_context(
        engine,
        tenant_id="default",
        cwd="/tmp/unbound-workdir",
        project_id="",
        prompt="audit us1 workload constraints",
    )
    assert result["mode"] == "compiled"
    lines = result["pack_text"].splitlines()
    guardrail_lines = [line for line in lines if line.startswith("Guardrail[")]
    assert any("G global keep" in line for line in guardrail_lines)
    assert any("G us-1 do not touch production" in line for line in guardrail_lines)
    assert lines[: len(guardrail_lines)] == guardrail_lines
    texts = [item.get("text", "") for item in result["memories"]]
    assert any("Global decision" in text for text in texts)
    assert any("read-only for audits" in text for text in texts)
    assert all("noise default project memory" not in text for text in texts)
    assert "noise default project memory" not in result["pack_text"]


def test_compile_embed_timeout_defaults_to_1500(tmp_path):
    cfg = Config.load(root=None, data_dir=tmp_path / "data", env={})
    assert cfg.compile_embed_timeout_ms == 1500
    override = Config.load(
        root=None,
        data_dir=tmp_path / "data",
        env={"TIERMEM_COMPILE_EMBED_TIMEOUT_MS": "750"},
    )
    assert override.compile_embed_timeout_ms == 750


async def test_compiler_default_embed_timeout_fails_open_within_budget(engine):
    _setup_project(engine)

    class SlowEmbedder:
        available = True

        async def embed_one(self, text):
            await asyncio.sleep(3.0)
            return [0.1, 0.2]

    started = time.monotonic()
    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="memory",
        embedder=SlowEmbedder(),
        max_total_ms=500,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.2
    assert result["mode"] == "compiled"
    assert "embed_timeout" in result["fallback_reason"]
    assert result["latency_ms"] < 1500
    assert result["pack_text"].splitlines()[0].startswith("Guardrail[hard]")


async def test_compiler_rerank_reorders_memories(engine):
    _setup_project(engine)
    requests = []

    async def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        docs = body["documents"]
        requests.append(body)
        # Force the last document to rank first.
        results = [
            {"index": idx, "relevance_score": 1.0 if idx == len(docs) - 1 else 0.1}
            for idx in range(len(docs))
        ]
        return httpx.Response(200, json={"results": results})

    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="memory preference decision",
        rerank_base_url="https://rerank.invalid/v1",
        rerank_model="BAAI/bge-reranker-v2-m3",
        rerank_transport=httpx.MockTransport(handler),
    )
    assert result["rerank_used"] is True
    assert result["rerank_status"] == "ok"
    assert requests and requests[0]["documents"]
    docs = requests[0]["documents"]
    assert result["memories"][0]["text"] == docs[-1]
    assert result["fallback_reason"] == ""


async def test_compiler_rerank_timeout_fails_open(engine):
    _setup_project(engine)
    deterministic = await compile_context(
        engine, tenant_id="default", project_id="proj", prompt="memory"
    )

    async def slow_handler(request):
        await asyncio.sleep(1.5)
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1.0}]})

    started = time.monotonic()
    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="memory",
        rerank_base_url="https://rerank.invalid/v1",
        rerank_model="BAAI/bge-reranker-v2-m3",
        rerank_timeout_ms=150,
        rerank_transport=httpx.MockTransport(slow_handler),
        breaker=RerankCircuitBreaker(threshold=2, cooldown_s=60),
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.5
    assert result["rerank_used"] is False
    assert result["rerank_status"] == "timeout"
    assert "rerank_timeout" in result["fallback_reason"]
    assert [m["text"] for m in result["memories"]] == [
        m["text"] for m in deterministic["memories"]
    ]
    assert result["latency_ms"] < 1500


async def test_compiler_enforces_sub_1_5s_with_slow_embed(engine):
    _setup_project(engine)

    class SlowEmbedder:
        available = True

        async def embed_one(self, text):
            await asyncio.sleep(2.0)
            return [0.1, 0.2]

    started = time.monotonic()
    result = await compile_context(
        engine,
        tenant_id="default",
        project_id="proj",
        prompt="memory",
        embedder=SlowEmbedder(),
        embed_timeout_ms=100,
        rerank_base_url="https://rerank.invalid/v1",
        rerank_model="m",
        rerank_timeout_ms=150,
        rerank_transport=httpx.MockTransport(
            lambda request: httpx.Response(500, json={"error": "down"})
        ),
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.5
    assert result["latency_ms"] < 1500
    assert "embed_timeout" in result["fallback_reason"]
    assert result["mode"] == "compiled"


async def test_context_compile_endpoint_http(app, config, local_client):
    engine = app.tiermem.engine
    _setup_project(engine)
    config.rerank_base_url = ""
    async with local_client() as c:
        response = await c.post(
            "/api/context/compile",
            json={
                "cwd": "/tmp/proj",
                "project_id": "proj",
                "agent_id": "",
                "prompt": "memory preference",
                "max_lines": 8,
                "max_chars": 900,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["mode"] == "compiled"
        assert data["latency_ms"] < 1500
        assert data["pack_text"].splitlines()[0].startswith("Guardrail[")
        assert isinstance(data["stage_latency_ms"], dict)
        assert "rerank_used" in data
        assert "fallback_reason" in data
