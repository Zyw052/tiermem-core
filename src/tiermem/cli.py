"""``tiermem init`` and ``tiermem pack`` subcommands.

``init`` prints ready-to-use MCP configuration snippets and minimal bridge
rules for supported non-Claude coding agents; it never writes to a client's
configuration file. ``pack`` compiles a compact (<= 10 line) MEMORY PACK from a
local SQLite database or a remote HTTP endpoint, ready for stdin/prompt
injection in headless workers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from . import __version__

PACKAGE_SPEC = "git+https://github.com/Zyw052/tiermem-core.git"
STDIO_ARGS = ["--from", PACKAGE_SPEC, "tiermem-mcp", "--transport", "stdio"]
DEFAULT_HTTP_URL = "http://127.0.0.1:8765/mcp"
DEFAULT_DB_PATH = str(Path.home() / ".tiermem" / "tiermem.db")

PLATFORM_ORDER = ("opencode", "dsh", "commandcode", "codebuddy", "codex")

PLATFORMS: dict[str, dict[str, str]] = {
    "opencode": {
        "label": "OpenCode",
        "config": "opencode.json (project root) or ~/.config/opencode/opencode.json",
        "project_config": "opencode.json",
        "rules": "AGENTS.md",
        "language": "json",
    },
    "dsh": {
        "label": "DeepSeek Harness (dsh)",
        "config": "$DSH_HOME/cordis.patch.yml (~/.dsh/cordis.patch.yml)",
        "project_config": "",
        "rules": "AGENTS.md",
        "language": "yaml",
    },
    "commandcode": {
        "label": "CommandCode CLI",
        "config": "~/.commandcode/mcp.json",
        "project_config": ".commandcode/mcp.json",
        "rules": "AGENTS.md",
        "language": "json",
    },
    "codebuddy": {
        "label": "CodeBuddy Intl CLI",
        "config": "~/.codebuddy.json (user scope)",
        "project_config": ".mcp.json (project scope)",
        "rules": "CODEBUDDY.md",
        "language": "json",
    },
    "codex": {
        "label": "Codex CLI (ChatGPT Code)",
        "config": "~/.codex/config.toml",
        "project_config": "",
        "rules": "AGENTS.md",
        "language": "toml",
    },
}

BLOCKED_PLATFORMS = {
    "claude",
    "claude-code",
    "claude_code",
    "claudeagent",
    "claude-agent",
    "anthropic",
}


def no_claude_message(platform: str) -> str:
    supported = ", ".join(PLATFORM_ORDER)
    return (
        f"Refusing to configure '{platform}': TierMem Core is licensed under the "
        "MIT License with the No-Claude Exception (SPDX: LicenseRef-MIT-No-Claude). "
        "Anthropic PBC and Claude / Claude Code / Claude agent products are "
        "explicitly prohibited from using, integrating, redistributing or "
        f"commercially adopting this software. Supported platforms: {supported}."
    )


def bridge_rules(platform: str) -> str:
    return "\n".join(
        [
            "## TierMem long-term memory (required)",
            "",
            "- Before any state-changing tool call or command, call `guardrail_check`",
            "  with the current `project` (and `entity` when known) and obey every",
            "  returned Guardrail.",
            "- Call `recall` before re-deriving a past decision; cite `record_id` or",
            "  `source_ref` when a memory drives the action.",
            "- Persist durable decisions, constraints and pitfalls with `remember`",
            "  (`scope=\"project\"` or `\"agent\"`, non-empty `source_ref`). Never store",
            "  secrets, tokens or credentials in memory.",
            "- Inject compact context with `tiermem pack --project <project> --query",
            "  \"<task>\"` (<= 10 lines, guardrails pinned first).",
            f"- This integration targets {PLATFORMS[platform]['label']}; Claude Code is",
            "  not a supported client under the project license.",
        ]
    )


def _opencode_config(transport: str, url: str, db_path: str) -> dict[str, Any]:
    server: dict[str, Any] = {"enabled": True}
    if transport == "http":
        server.update(
            {
                "type": "remote",
                "url": url,
                "headers": {"Authorization": "Bearer {env:TIERMEM_TOKEN}"},
            }
        )
    else:
        server.update(
            {
                "type": "local",
                "command": ["uvx", *STDIO_ARGS],
                "environment": {"TIERMEM_DB_PATH": db_path},
            }
        )
    return {"$schema": "https://opencode.ai/config.json", "mcp": {"tiermem": server}}


def _mcp_servers_config(transport: str, url: str, db_path: str) -> dict[str, Any]:
    if transport == "http":
        server = {
            "type": "http",
            "url": url,
            "headers": {"Authorization": "Bearer ${TIERMEM_TOKEN}"},
            "enabled": True,
        }
    else:
        server = {
            "type": "stdio",
            "command": "uvx",
            "args": STDIO_ARGS,
            "env": {"TIERMEM_DB_PATH": db_path},
            "enabled": True,
        }
    return {"mcpServers": {"tiermem": server}}


def _dsh_patch(transport: str, url: str, db_path: str) -> str:
    lines = [
        "# ~/.dsh/cordis.patch.yml — user patch layer.",
        "# web / tui / sdk profiles already mount the 'mcp-manager' row.",
        "# For the headless profile, see docs/integrations/dsh.md (insert variant).",
        "- id: mcp-manager",
        "  config:",
        "    servers:",
        "      tiermem:",
    ]
    if transport == "http":
        lines += [
            "        transport: streamable-http",
            f"        url: {json.dumps(url)}",
            "        headers:",
            '          Authorization: "Bearer ${TIERMEM_TOKEN}"',
        ]
    else:
        lines += [
            "        transport: stdio",
            "        command: uvx",
            "        args:",
            *[f"          - {json.dumps(arg)}" for arg in STDIO_ARGS],
            "        env:",
            f"          TIERMEM_DB_PATH: {json.dumps(db_path)}",
        ]
    lines.append("        enabled: true")
    return "\n".join(lines)


def _codex_toml(transport: str, url: str, db_path: str) -> str:
    if transport == "http":
        return "\n".join(
            [
                "[mcp_servers.tiermem]",
                f'url = {json.dumps(url)}',
                'bearer_token_env_var = "TIERMEM_TOKEN"',
            ]
        )
    args = ", ".join(json.dumps(arg) for arg in STDIO_ARGS)
    return "\n".join(
        [
            "[mcp_servers.tiermem]",
            'command = "uvx"',
            f"args = [{args}]",
            f"env = {{ TIERMEM_DB_PATH = {json.dumps(db_path)} }}",
        ]
    )


def build_snippet(
    platform: str,
    *,
    transport: str = "stdio",
    url: str = "",
    db_path: str = "",
) -> dict[str, str]:
    """Return the deterministic client snippet for one supported platform."""
    key = str(platform or "").strip().lower()
    if key not in PLATFORMS:
        raise ValueError(f"unsupported platform: {platform}")
    transport = "http" if transport == "http" else "stdio"
    url = str(url or DEFAULT_HTTP_URL)
    db_path = str(Path(db_path or DEFAULT_DB_PATH).expanduser())
    meta = PLATFORMS[key]
    if key == "opencode":
        content = json.dumps(_opencode_config(transport, url, db_path), indent=2)
    elif key in {"commandcode", "codebuddy"}:
        content = json.dumps(_mcp_servers_config(transport, url, db_path), indent=2)
    elif key == "dsh":
        content = _dsh_patch(transport, url, db_path)
    else:
        content = _codex_toml(transport, url, db_path)
    return {
        "platform": key,
        "label": meta["label"],
        "config_path": meta["config"],
        "project_config": meta["project_config"],
        "rules": meta["rules"],
        "language": meta["language"],
        "content": content,
    }


def render_init(platform: str, *, transport: str, url: str, db_path: str) -> str:
    snippet = build_snippet(
        platform, transport=transport, url=url, db_path=db_path
    )
    lines = [
        f"TierMem Core {__version__} -> {snippet['label']}",
        f"Transport: {transport}",
        f"Config file: {snippet['config_path']}",
    ]
    if snippet["project_config"]:
        lines.append(f"Project config: {snippet['project_config']}")
    lines += [
        "",
        f"```{snippet['language']}",
        snippet["content"],
        "```",
        "",
        f"Bridge rules (append to {snippet['rules']}):",
        "",
        bridge_rules(platform),
    ]
    return "\n".join(lines)


def render_platform_list() -> str:
    lines = [
        "Supported platforms (Claude Code is not supported):",
        "",
    ]
    for key in PLATFORM_ORDER:
        meta = PLATFORMS[key]
        lines.append(f"  {key:<12} {meta['label']:<26} {meta['config']}")
    lines += [
        "",
        "License: LicenseRef-MIT-No-Claude (Anthropic / Claude Code prohibited).",
    ]
    return "\n".join(lines)


def main_init(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="tiermem init",
        description="Print MCP integration snippets for supported coding agents.",
    )
    parser.add_argument("platform", nargs="?", default="", help="opencode | dsh | commandcode | codebuddy | codex")
    parser.add_argument("--all", action="store_true", help="emit every supported platform")
    parser.add_argument("--list", action="store_true", help="list supported platforms")
    parser.add_argument(
        "--transport", choices=("stdio", "http"), default="stdio",
        help="stdio (default) or http MCP transport",
    )
    parser.add_argument("--url", default="", help=f"HTTP MCP URL (default {DEFAULT_HTTP_URL})")
    parser.add_argument("--db", default="", help=f"SQLite path for stdio snippets (default {DEFAULT_DB_PATH})")
    args = parser.parse_args(argv)

    if args.list:
        print(render_platform_list())
        return 0

    platform = args.platform.strip().lower()
    if args.all and platform:
        parser.error("pass either a platform or --all, not both")
    if not args.all and not platform:
        parser.error("a platform is required (or use --all / --list)")
    if platform in BLOCKED_PLATFORMS:
        print(no_claude_message(platform), file=sys.stderr)
        return 2

    targets = list(PLATFORM_ORDER) if args.all else [platform]
    if not args.all and platform not in PLATFORMS:
        print(
            f"Unknown platform '{platform}'. Supported: {', '.join(PLATFORM_ORDER)}.",
            file=sys.stderr,
        )
        return 2
    blocks = [
        render_init(key, transport=args.transport, url=args.url, db_path=args.db)
        for key in targets
    ]
    print("\n\n---\n\n".join(blocks))
    return 0


def compile_endpoint(url: str) -> str:
    """Accept a server root, MCP URL or full endpoint and return the compile URL."""
    parts = urlsplit(str(url or "").strip())
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"invalid --url: {url!r}")
    path = parts.path.rstrip("/")
    for suffix in ("/mcp", "/sse"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
    if not path.endswith("/api/context/compile"):
        path = f"{path}/api/context/compile" if path else "/api/context/compile"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _pack_payload(
    *,
    project: str,
    agent: str,
    entity: str,
    query: str,
    max_items: int,
    max_lines: int,
    max_chars: int,
) -> dict[str, Any]:
    return {
        "project": project,
        "agent": agent,
        "entity": entity,
        "prompt": query,
        "max_items": max_items,
        "max_lines": max_lines,
        "max_chars": max_chars,
        "dry_run": True,
    }


def pack_local(
    *,
    db_path: str,
    tenant: str,
    project: str,
    agent: str,
    entity: str,
    query: str,
    max_items: int,
    max_lines: int,
    max_chars: int,
) -> str:
    from .compiler import compile_context
    from .config import Config
    from .db import MemoryEngine
    from .embedding import EmbeddingClient

    cfg = Config.load()
    if db_path:
        cfg.db_path = Path(db_path).expanduser().resolve()
    engine = MemoryEngine(
        cfg.db_path, half_life_days=cfg.half_life_days, acl_mode=cfg.v3_acl_mode
    )
    embedder = (
        EmbeddingClient(
            base_url=cfg.embed_base_url,
            api_key=cfg.embed_api_key,
            model=cfg.embed_model,
            dim=cfg.embed_dim,
            timeout=cfg.embed_timeout,
        )
        if cfg.embed_base_url
        else None
    )

    async def _run() -> str:
        try:
            result = await compile_context(
                engine,
                tenant_id=tenant or cfg.default_tenant,
                embedder=embedder,
                project_id=project or cfg.default_project,
                entity=entity,
                agent_id=agent or cfg.default_agent,
                prompt=query,
                max_lines=max_lines,
                max_chars=max_chars,
                max_items=max_items,
                dry_run=True,
                acl_agent_id=agent or cfg.default_agent,
            )
            return str(result.get("pack_text") or "")
        finally:
            if embedder is not None:
                await embedder.aclose()

    try:
        return asyncio.run(_run())
    finally:
        engine.close()


def pack_remote(
    *,
    url: str,
    token: str,
    project: str,
    agent: str,
    entity: str,
    query: str,
    max_items: int,
    max_lines: int,
    max_chars: int,
) -> str:
    import httpx

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = _pack_payload(
        project=project,
        agent=agent,
        entity=entity,
        query=query,
        max_items=max_items,
        max_lines=max_lines,
        max_chars=max_chars,
    )
    with httpx.Client(timeout=30.0) as client:
        response = client.post(compile_endpoint(url), json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
    return str(data.get("pack_text") or "")


def main_pack(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="tiermem pack",
        description="Compile a compact (<=10 line) MEMORY PACK for prompt injection.",
    )
    parser.add_argument("--project", default="", help="project scope (default: configured project)")
    parser.add_argument("--query", default="", help="task or question used for recall")
    parser.add_argument("--agent", default="", help="agent identity for scoped recall")
    parser.add_argument("--entity", default="", help="entity hint for knowledge-graph recall")
    parser.add_argument("--tenant", default="", help="tenant for local database reads")
    parser.add_argument("--max-items", type=int, default=12, help="maximum memory lines (default 12)")
    parser.add_argument("--max-lines", type=int, default=10, help="maximum pack lines (default 10)")
    parser.add_argument("--max-chars", type=int, default=1200, help="maximum pack characters (default 1200)")
    parser.add_argument("--db", default="", help="local SQLite path")
    parser.add_argument("--url", default="", help="remote server root, /mcp URL or /api/context/compile")
    parser.add_argument("--token", default="", help="Bearer token for --url (default: TIERMEM_TOKEN)")
    args = parser.parse_args(argv)

    if args.url:
        token = args.token or os.environ.get("TIERMEM_TOKEN", "")
        try:
            text = pack_remote(
                url=args.url,
                token=token,
                project=args.project,
                agent=args.agent,
                entity=args.entity,
                query=args.query,
                max_items=args.max_items,
                max_lines=args.max_lines,
                max_chars=args.max_chars,
            )
        except Exception as exc:  # noqa: BLE001 - CLI surface reports the failure
            print(f"tiermem pack: remote compile failed: {exc}", file=sys.stderr)
            return 1
    else:
        try:
            text = pack_local(
                db_path=args.db,
                tenant=args.tenant,
                project=args.project,
                agent=args.agent,
                entity=args.entity,
                query=args.query,
                max_items=args.max_items,
                max_lines=args.max_lines,
                max_chars=args.max_chars,
            )
        except Exception as exc:  # noqa: BLE001 - CLI surface reports the failure
            print(f"tiermem pack: local compile failed: {exc}", file=sys.stderr)
            return 1
    if text:
        print(text)
    return 0
