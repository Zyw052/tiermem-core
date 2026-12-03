"""Single FastMCP + Starlette application.

One process serves:
  * ``/mcp``            Streamable HTTP MCP
  * ``/sse`` + ``/messages/``  legacy SSE fallback
  * ``/healthz``        public health probe
  * ``/`` and ``/ui``   embedded zero-build Web UI
  * ``/api/*``          REST for the UI (status / memories / config / backup)

Authentication is localhost-trust or Bearer (see :mod:`tiermem.auth`).
"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from . import __version__
from .auth import AuthMiddleware, current_identity
from .config import Config
from .db import SCOPES, MemoryEngine
from .embedding import EmbeddingClient, probe_embedding

logger = logging.getLogger("tiermem.server")

TOOL_NAMES = ["remember", "recall", "forget", "profile", "list"]

_WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


def _json(payload: dict[str, Any], status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status)


def _error(message: str, status: int = 400) -> JSONResponse:
    return _json({"ok": False, "error": message}, status)


def create_app(config: Config | None = None) -> Any:
    config = config or Config.load()
    config.ensure_dirs()
    engine = MemoryEngine(config.db_path, half_life_days=config.half_life_days)
    embedder = EmbeddingClient(
        base_url=config.embed_base_url,
        api_key=config.embed_api_key,
        model=config.embed_model,
        dim=config.embed_dim,
        timeout=config.embed_timeout,
    )

    security = None
    try:
        security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    except Exception:  # pragma: no cover - SDK variant without the option
        security = None

    mcp = FastMCP(
        name="tiermem-core",
        instructions=(
            "tiermem-core: single-file SQLite long-term memory. "
            "remember writes, recall searches, forget erases, profile reports, "
            "list enumerates. Scopes: global | project | agent."
        ),
        stateless_http=True,
        json_response=True,
        streamable_http_path="/mcp",
        sse_path="/sse",
        message_path="/messages/",
        transport_security=security,
    )

    def _who() -> Any:
        return current_identity(config)

    # ----------------------------------------------------------- MCP tools
    @mcp.tool()
    async def remember(
        text: str,
        scope: str = "",
        project: str = "",
        agent: str = "",
        user_id: str = "",
        tags: str = "",
        meta: dict[str, Any] | None = None,
        related_to: str = "",
        dedupe_key: str = "",
        dedupe: bool = True,
    ) -> dict[str, Any]:
        """Write or upsert one long-term memory. Scope: global | project | agent.

        ``dedupe`` (default true) updates an existing same-scope record when the
        ``dedupe_key`` matches or the content is identical / near-exact, instead
        of appending duplicate rows.
        """
        identity = _who()
        content = str(text or "").strip()
        if not content:
            return {"ok": False, "error": "text must not be empty"}
        target_scope = scope or config.default_scope
        try:
            vector = await embedder.embed_one(content) if embedder.available else []
            outcome = engine.remember(
                tenant_id=identity.tenant_id,
                project_id=project or identity.project_id,
                agent_id=agent or identity.agent_id,
                scope=target_scope,
                text=content,
                user_id=user_id or identity.user_id,
                tags=tags,
                meta=meta,
                embedding=vector,
                related_to=related_to,
                dedupe_key=dedupe_key,
                dedupe=dedupe,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "id": outcome["id"],
            "action": outcome["action"],
            "scope": outcome["scope"],
            "tenant_id": identity.tenant_id,
            "project": project or identity.project_id,
            "agent": agent or identity.agent_id,
            "dedupe_key": outcome["dedupe_key"],
            "embedded": bool(vector),
        }

    @mcp.tool()
    async def recall(
        query: str,
        scope: str = "",
        project: str = "",
        agent: str = "",
        limit: int = 6,
        user_id: str = "",
    ) -> dict[str, Any]:
        """Search memories with FTS5/BM25 + time decay (+ optional embeddings)."""
        identity = _who()
        text = str(query or "").strip()
        try:
            vector = await embedder.embed_one(text) if (embedder.available and text) else []
            hits = engine.search(
                tenant_id=identity.tenant_id,
                project_id=project or identity.project_id,
                agent_id=agent or identity.agent_id,
                scope=scope or "agent",
                query=text,
                limit=limit,
                query_vector=vector,
                half_life_days=config.half_life_days,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "count": len(hits),
            "tenant_id": identity.tenant_id,
            "embedding": bool(vector),
            "hits": hits,
        }

    @mcp.tool()
    async def forget(
        record_id: str = "",
        scope: str = "",
        project: str = "",
        agent: str = "",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Erase one record, or a scope/project/agent range (bulk needs confirm)."""
        identity = _who()
        try:
            if record_id:
                deleted = engine.delete(
                    tenant_id=identity.tenant_id, record_id=record_id
                )
                action = "delete_record"
            else:
                if not scope and not project and not agent:
                    if not confirm:
                        return {"ok": False, "error": "bulk erase requires confirm=true"}
                deleted = engine.delete(
                    tenant_id=identity.tenant_id,
                    project_id=project or (identity.project_id if scope or agent else None),
                    agent_id=agent or None,
                    scope=scope or None,
                )
                action = "erase_range"
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "action": action, "deleted": deleted,
                "tenant_id": identity.tenant_id}

    @mcp.tool()
    async def profile(project: str = "", agent: str = "") -> dict[str, Any]:
        """Identity, memory counts, search modes and database info."""
        identity = _who()
        stats = engine.stats(identity.tenant_id)
        return {
            "ok": True,
            "service": "tiermem-core",
            "version": __version__,
            "identity": identity.as_dict(),
            "project": project or identity.project_id,
            "agent": agent or identity.agent_id,
            "stats": stats,
            "embedding": embedder.describe(),
            "scopes": list(SCOPES),
            "auth_mode": identity.auth_mode,
        }

    @mcp.tool(name="list")
    async def list_memories(
        scope: str = "",
        project: str = "",
        agent: str = "",
        limit: int = 20,
        offset: int = 0,
        query: str = "",
        since: float = 0.0,
    ) -> dict[str, Any]:
        """Enumerate memories visible to the caller, newest first."""
        identity = _who()
        try:
            items, total = engine.list_memories(
                tenant_id=identity.tenant_id,
                project_id=project or identity.project_id,
                agent_id=agent or identity.agent_id,
                scope=scope or "agent",
                query=str(query or ""),
                limit=limit,
                offset=offset,
                since=since or None,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "count": len(items), "total": total, "items": items}

    # ----------------------------------------------------------- ASGI base
    app = mcp.streamable_http_app()
    for route in mcp.sse_app().routes:
        app.router.routes.append(route)

    # ------------------------------------------------------------ REST / UI
    async def healthz(request: Request) -> JSONResponse:
        return _json({
            "status": "ok",
            "service": "tiermem-core",
            "version": __version__,
            "tools": TOOL_NAMES,
            "protocols": {
                "streamable_http": "/mcp",
                "sse": "/sse",
                "messages": "/messages/",
            },
            "embedding": embedder.available,
            "fts5": engine.stats(config.default_tenant)["fts5"],
        })

    async def index(request: Request) -> Response:
        html = _WEB_INDEX.read_text("utf-8")
        return HTMLResponse(html)

    async def api_status(request: Request) -> JSONResponse:
        identity = _who()
        stats = engine.stats(identity.tenant_id)
        return _json({
            "ok": True,
            "service": "tiermem-core",
            "version": __version__,
            "identity": identity.as_dict(),
            "stats": stats,
            "embedding": embedder.describe(),
            "config": config.public(),
            "tools": TOOL_NAMES,
            "endpoints": {
                "mcp": "/mcp",
                "sse": "/sse",
                "healthz": "/healthz",
                "ui": "/",
                "memories": "/api/memories",
                "config": "/api/config",
                "test_embedding": "/api/config/test-embedding",
                "backup": "/api/backup",
            },
        })

    async def api_memories(request: Request) -> JSONResponse:
        identity = _who()
        params = request.query_params
        project = params.get("project") or identity.project_id
        agent = params.get("agent") or identity.agent_id
        scope = params.get("scope") or "agent"
        limit = _safe_int(params.get("limit"), 50)
        offset = _safe_int(params.get("offset"), 0)
        query = params.get("query") or ""
        try:
            items, total = engine.list_memories(
                tenant_id=identity.tenant_id,
                project_id=project,
                agent_id=agent,
                scope=scope,
                query=query,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            return _error(str(exc))
        return _json({"ok": True, "count": len(items), "total": total,
                      "items": items, "scope": scope, "project": project,
                      "agent": agent})

    async def api_add_memory(request: Request) -> JSONResponse:
        identity = _who()
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error("invalid JSON body")
        if not isinstance(body, dict):
            return _error("JSON object required")
        text = str(body.get("text") or "").strip()
        if not text:
            return _error("text must not be empty")
        try:
            vector = await embedder.embed_one(text) if embedder.available else []
            outcome = engine.remember(
                tenant_id=identity.tenant_id,
                project_id=str(body.get("project") or identity.project_id),
                agent_id=str(body.get("agent") or identity.agent_id),
                scope=str(body.get("scope") or config.default_scope),
                text=text,
                user_id=str(body.get("user_id") or identity.user_id),
                tags=body.get("tags"),
                meta=body.get("meta") if isinstance(body.get("meta"), dict) else None,
                embedding=vector,
                related_to=body.get("related_to"),
                dedupe_key=str(body.get("dedupe_key") or ""),
                dedupe=bool(body.get("dedupe", True)),
            )
        except ValueError as exc:
            return _error(str(exc))
        item = engine.get(outcome["id"], tenant_id=identity.tenant_id)
        return _json({
            "ok": True,
            "id": outcome["id"],
            "action": outcome["action"],
            "item": item,
            "embedded": bool(vector),
        })

    async def api_delete_memory(request: Request) -> JSONResponse:
        identity = _who()
        record_id = request.path_params.get("record_id", "")
        deleted = engine.delete(tenant_id=identity.tenant_id, record_id=record_id)
        return _json({"ok": True, "deleted": deleted, "id": record_id})

    async def api_get_config(request: Request) -> JSONResponse:
        return _json({
            "ok": True,
            "config": config.public(),
            "embedding": embedder.describe(),
            "env_hint": {
                "TIERMEM_TOKENS": "token:tenant:project:agent",
                "TIERMEM_EMBED_BASE_URL": "https://api-inference.modelscope.cn/v1",
                "TIERMEM_EMBED_MODEL": "BAAI/bge-m3",
            },
        })

    async def api_set_config(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _error("invalid JSON body")
        if not isinstance(body, dict):
            return _error("JSON object required")
        emb = body.get("embedding") if isinstance(body.get("embedding"), dict) else body
        updates: dict[str, Any] = {}
        for src, dst in (
            ("base_url", "embed_base_url"),
            ("api_key", "embed_api_key"),
            ("model", "embed_model"),
            ("dim", "embed_dim"),
            ("timeout", "embed_timeout"),
        ):
            if src in emb:
                updates[dst] = emb[src]
        if "half_life_days" in body:
            updates["half_life_days"] = body["half_life_days"]
        if "default_scope" in body:
            updates["default_scope"] = body["default_scope"]
        if "default_project" in body:
            updates["default_project"] = body["default_project"]
        if "default_agent" in body:
            updates["default_agent"] = body["default_agent"]
        if not updates:
            return _error("no supported settings supplied")
        try:
            config.save_runtime(updates)
        except OSError as exc:
            return _error(f"cannot persist settings: {exc}", 500)
        embedder.reconfigure(
            base_url=config.embed_base_url,
            api_key=config.embed_api_key,
            model=config.embed_model,
            dim=config.embed_dim,
            timeout=config.embed_timeout,
        )
        engine.half_life_days = config.half_life_days
        return _json({"ok": True, "config": config.public(),
                      "embedding": embedder.describe()})

    async def api_test_embedding(request: Request) -> JSONResponse:
        """Probe the configured or supplied embedding endpoint (no persistence)."""
        body: dict[str, Any] = {}
        try:
            raw = await request.json()
            if isinstance(raw, dict):
                body = raw
        except Exception:  # noqa: BLE001 - empty body means "use saved config"
            body = {}
        emb = body.get("embedding") if isinstance(body.get("embedding"), dict) else body

        def pick(name: str, saved: Any) -> Any:
            return emb[name] if name in emb else saved

        result = await probe_embedding(
            base_url=str(pick("base_url", config.embed_base_url) or ""),
            api_key=str(pick("api_key", config.embed_api_key) or ""),
            model=str(pick("model", config.embed_model) or "BAAI/bge-m3"),
            dim=_safe_int(pick("dim", config.embed_dim), config.embed_dim),
            timeout=_safe_float(pick("timeout", config.embed_timeout), config.embed_timeout),
        )
        return _json(result, 200 if result.get("ok") else 400)

    async def api_backup(request: Request) -> Response:
        fd, tmp = tempfile.mkstemp(prefix="tiermem-backup-", suffix=".db")
        import os

        os.close(fd)
        try:
            engine.backup_to(tmp)
        except Exception as exc:  # noqa: BLE001
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return _error(f"backup failed: {exc}", 500)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"tiermem-{stamp}.db"
        return FileResponse(
            tmp,
            media_type="application/vnd.sqlite3",
            filename=filename,
            background=BackgroundTask(_unlink, tmp),
        )

    for path, endpoint, methods in (
        ("/healthz", healthz, ["GET"]),
        ("/", index, ["GET"]),
        ("/ui", index, ["GET"]),
        ("/api/status", api_status, ["GET"]),
        ("/api/memories", api_memories, ["GET"]),
        ("/api/memories", api_add_memory, ["POST"]),
        ("/api/memories/{record_id}", api_delete_memory, ["DELETE"]),
        ("/api/config", api_get_config, ["GET"]),
        ("/api/config", api_set_config, ["POST"]),
        ("/api/config/test-embedding", api_test_embedding, ["POST"]),
        ("/api/backup", api_backup, ["GET"]),
    ):
        app.add_route(path, endpoint, methods=methods)

    wrapped = AuthMiddleware(app, config)

    def shutdown() -> None:
        engine.close()

    wrapped.tiermem = SimpleNamespace(
        config=config,
        engine=engine,
        embedder=embedder,
        mcp=mcp,
        inner_app=app,
        shutdown=shutdown,
    )
    return wrapped


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _unlink(path: str) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


class _LazyApp:
    """Import-time zero side effects; build on first lifespan/request."""

    def __init__(self) -> None:
        self._inner: AuthMiddleware | None = None

    async def __call__(self, scope, receive, send) -> None:
        if self._inner is None:
            self._inner = create_app()
        await self._inner(scope, receive, send)


#: uvicorn tiermem.server:app
app = _LazyApp()
