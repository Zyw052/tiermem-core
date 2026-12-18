"""MCP reverse-proxy Host/Origin validation regression tests."""
from __future__ import annotations

from pathlib import Path

import httpx

from tiermem.auth import mcp_allowed_hosts, mcp_allowed_origins
from tiermem.config import Config
from tiermem.server import create_app

ROOT = Path(__file__).resolve().parent.parent

INITIALIZE_PAYLOAD = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "tiermem-pytest", "version": "1.0.0"},
    },
}


def _config(tmp_path: Path, **env: str) -> Config:
    values = {"HOME": str(tmp_path / "home"), **env}
    cfg = Config.load(root=ROOT, data_dir=tmp_path / "data", env=values)
    cfg.tokens = {
        "tok_a": {"tenant": "tenant_a", "project": "p1", "agent": "a1", "user": "u1"}
    }
    return cfg


async def _initialize(config: Config, headers: dict[str, str], *, client_host: str = "203.0.113.10"):
    application = create_app(config)
    inner_app = application.tiermem.inner_app
    try:
        transport = httpx.ASGITransport(app=application, client=(client_host, 51234))
        async with inner_app.router.lifespan_context(inner_app):
            async with httpx.AsyncClient(
                transport=transport, base_url="https://testserver", timeout=15.0
            ) as client:
                return await client.post(
                    "/mcp",
                    json=INITIALIZE_PAYLOAD,
                    headers={
                        "Accept": "application/json, text/event-stream",
                        "Authorization": "Bearer tok_a",
                        **headers,
                    },
                )
    finally:
        application.tiermem.shutdown()


async def test_loopback_host_allowed_out_of_the_box(tmp_path):
    cfg = _config(tmp_path)
    response = await _initialize(
        cfg, {"Host": "127.0.0.1"}, client_host="127.0.0.1"
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["serverInfo"]["name"] == "tiermem-core"


async def test_mcp_initialize_rejects_untrusted_proxy_host(tmp_path):
    cfg = _config(tmp_path)
    response = await _initialize(cfg, {"Host": "mem.example.com"})
    assert response.status_code == 421
    assert response.text == "Invalid Host header"


async def test_mcp_initialize_allows_configured_proxy_host_via_env(tmp_path):
    cfg = _config(tmp_path, TIERMEM_ALLOWED_HOSTS="mem.example.com")
    for host in ("mem.example.com", "mem.example.com:443"):
        response = await _initialize(cfg, {"Host": host})
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["protocolVersion"]
        assert result["serverInfo"]["name"] == "tiermem-core"

    proxy_origin = await _initialize(
        cfg,
        {"Host": "mem.example.com", "Origin": "https://mem.example.com"},
    )
    assert proxy_origin.status_code == 200, proxy_origin.text

    bad_origin = await _initialize(
        cfg,
        {"Host": "mem.example.com", "Origin": "https://evil.example"},
    )
    assert bad_origin.status_code == 403
    assert bad_origin.text == "Invalid Origin header"


async def test_explicit_allowed_origin_and_host_port_pattern(tmp_path):
    cfg = _config(
        tmp_path,
        TIERMEM_ALLOWED_HOSTS="mem.example.com:8443",
        TIERMEM_ALLOWED_ORIGINS="https://portal.example.com",
    )
    allowed_host = await _initialize(cfg, {"Host": "mem.example.com:8443"})
    assert allowed_host.status_code == 200, allowed_host.text

    wrong_port = await _initialize(cfg, {"Host": "mem.example.com:9999"})
    assert wrong_port.status_code == 421

    allowed_origin = await _initialize(
        cfg,
        {"Host": "mem.example.com:8443", "Origin": "https://portal.example.com"},
    )
    assert allowed_origin.status_code == 200, allowed_origin.text


def test_mcp_host_and_origin_pattern_helpers(tmp_path):
    cfg = _config(
        tmp_path,
        TIERMEM_ALLOWED_HOSTS=" mem.example.com , [::1]:8443 , localhost ",
        TIERMEM_ALLOWED_ORIGINS="https://portal.example.com/",
    )
    assert cfg.allowed_hosts == "mem.example.com , [::1]:8443 , localhost"
    hosts = mcp_allowed_hosts(cfg)
    for expected in (
        "localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*",
        "[::1]", "[::1]:*", "mem.example.com", "mem.example.com:*",
        "[::1]:8443",
    ):
        assert expected in hosts
    origins = mcp_allowed_origins(cfg)
    for expected in (
        "https://mem.example.com",
        "https://mem.example.com:*",
        "http://mem.example.com",
        "https://portal.example.com",
        "https://portal.example.com:*",
    ):
        assert expected in origins
    public = cfg.public()
    assert public["allowed_hosts"] == cfg.allowed_hosts
    assert public["allowed_origins"] == cfg.allowed_origins
