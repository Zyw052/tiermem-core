"""Shared fixtures: isolated temp DB, localhost and remote ASGI clients, MCP client."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiermem.config import Config  # noqa: E402


@pytest.fixture
def config(tmp_path):
    cfg = Config.load(root=ROOT, data_dir=tmp_path / "data", env={})
    cfg.allow_localhost = True
    cfg.allowed_hosts = "testserver"
    cfg.embed_base_url = ""
    cfg.embed_api_key = ""
    cfg.tokens = {
        "tok_a": {"tenant": "tenant_a", "project": "p1", "agent": "a1", "user": "u1"},
        "tok_b": {"tenant": "tenant_b", "project": "p2", "agent": "a2", "user": "u2"},
    }
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def app(config):
    from tiermem.server import create_app

    application = create_app(config)
    try:
        yield application
    finally:
        application.tiermem.shutdown()


@pytest.fixture
def engine(app):
    return app.tiermem.engine


class _ASGIClient:
    """Async context manager that runs the app lifespan exactly once."""

    def __init__(self, app, *, client_host: str = "127.0.0.1", token: str = "") -> None:
        self.app = app
        self.client_host = client_host
        self.token = token
        self._cm = None
        self.client = None

    async def __aenter__(self):
        import httpx

        transport = httpx.ASGITransport(
            app=self.app, client=(self.client_host, 51234)
        )
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        self.client = httpx.AsyncClient(
            transport=transport, base_url="https://testserver", headers=headers, timeout=15.0
        )
        await self.client.__aenter__()
        return self.client

    async def __aexit__(self, *exc):
        await self.client.__aexit__(*exc)


@pytest.fixture
def local_client(app):
    def make(**kwargs):
        return _ASGIClient(app, client_host="127.0.0.1", **kwargs)

    return make


@pytest.fixture
def remote_client(app):
    def make(token: str = "", **kwargs):
        return _ASGIClient(app, client_host="203.0.113.10", token=token, **kwargs)

    return make


class McpHttp:
    """Minimal Streamable HTTP JSON-RPC client for end-to-end tests."""

    def __init__(self, client, token: str = "") -> None:
        self.client = client
        self.token = token
        self.session_id: str | None = None
        self._id = 0

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    async def _post(self, method: str, params: dict[str, Any], *, notify: bool = False):
        self._id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            body["id"] = self._id
        response = await self.client.post("/mcp", json=body, headers=self._headers())
        sid = response.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid
        return response

    async def initialize(self):
        response = await self._post(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "tiermem-pytest", "version": "1.0.0"},
            },
        )
        await self._post("notifications/initialized", {}, notify=True)
        return response

    async def tools_list(self):
        return await self._post("tools/list", {})

    async def tools_call(self, name: str, arguments: dict[str, Any]):
        return await self._post("tools/call", {"name": name, "arguments": arguments})

    @staticmethod
    def payload(response) -> dict[str, Any]:
        result = response.json()["result"]
        structured = result.get("structuredContent") or {}
        if "result" in structured:
            value = structured["result"]
            return value if isinstance(value, dict) else {"result": value}
        for item in result.get("content", []) or []:
            if item.get("type") == "text":
                try:
                    parsed = json.loads(item["text"])
                    return parsed if isinstance(parsed, dict) else {"result": parsed}
                except (ValueError, TypeError):
                    return {"text": item["text"]}
        return result


@pytest.fixture
def mcp():
    return McpHttp


@pytest.fixture
def live_server(app):
    """Real uvicorn worker on a random loopback port; torn down deterministically."""
    import inspect
    import socket
    import threading
    import time

    import uvicorn

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    kwargs = {
        "app": app,
        "host": "127.0.0.1",
        "port": port,
        "log_level": "warning",
        "lifespan": "on",
    }
    if "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config.__init__).parameters:
        kwargs["timeout_graceful_shutdown"] = 2
    server = uvicorn.Server(uvicorn.Config(**kwargs))
    thread = threading.Thread(target=server.run, daemon=True, name="tiermem-test-uvicorn")
    thread.start()
    for _ in range(250):
        if server.started:
            break
        time.sleep(0.02)
    assert server.started, "uvicorn failed to start in time"
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive(), "uvicorn thread did not exit"
        check = socket.socket()
        try:
            check.bind(("127.0.0.1", port))
        finally:
            check.close()
