"""``tiermem init`` / ``tiermem pack`` CLI and license metadata consistency."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

try:  # Python 3.10 compatibility
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib

import tiermem
from tiermem.cli import (
    PLATFORM_ORDER,
    PLATFORMS,
    build_snippet,
    compile_endpoint,
)
from tiermem.db import MemoryEngine

ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    base = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("TIERMEM_")
    }
    base["PYTHONPATH"] = str(ROOT / "src")
    base["PYTHONDONTWRITEBYTECODE"] = "1"
    if env:
        base.update(env)
    return subprocess.run(
        [sys.executable, "-m", "tiermem", *args],
        cwd=ROOT,
        env=base,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def seed(db: Path, *, project: str = "demo", count: int = 4) -> None:
    engine = MemoryEngine(db)
    try:
        engine.add_guardrail(
            tenant_id="default",
            rule="Never call the notification gateway from tests",
            scope="project",
            project=project,
            severity="hard",
        )
        for index in range(count):
            engine.remember(
                tenant_id="default",
                project_id=project,
                agent_id="worker",
                scope="agent",
                text=f"Decision {index}: keep SQLite WAL single-writer writes",
                source_ref=f"note:{index}",
            )
    finally:
        engine.close()


@pytest.mark.parametrize("platform", PLATFORM_ORDER)
def test_init_emits_platform_specific_snippet(platform):
    result = run_cli("init", platform)
    assert result.returncode == 0, result.stderr
    snippet = build_snippet(platform)
    assert snippet["label"] in result.stdout
    assert snippet["config_path"] in result.stdout
    assert snippet["rules"] in result.stdout
    assert "Guardrail" in result.stdout
    assert "```" in result.stdout

    if snippet["language"] == "json":
        parsed = json.loads(snippet["content"])
        if platform == "opencode":
            server = parsed["mcp"]["tiermem"]
            assert server["type"] == "local"
            assert server["command"][0] == "uvx"
            assert "tiermem-mcp" in server["command"]
            assert server["environment"]["TIERMEM_DB_PATH"].endswith("tiermem.db")
        else:
            server = parsed["mcpServers"]["tiermem"]
            assert parsed["mcpServers"]["tiermem"]["type"] == "stdio"
            assert server["command"] == "uvx"
            assert server["args"][-2:] == ["--transport", "stdio"]
    elif snippet["language"] == "toml":
        assert "[mcp_servers.tiermem]" in snippet["content"]
        assert 'command = "uvx"' in snippet["content"]
        assert "TIERMEM_DB_PATH" in snippet["content"]
    else:
        assert "- id: mcp-manager" in snippet["content"]
        assert "transport: stdio" in snippet["content"]
        assert "TIERMEM_DB_PATH" in snippet["content"]
        assert "tiermem-mcp" in snippet["content"]


@pytest.mark.parametrize("platform", PLATFORM_ORDER)
def test_init_http_transport_uses_url_and_token_env(platform):
    result = run_cli(
        "init", platform, "--transport", "http",
        "--url", "https://mem.example.com/mcp",
    )
    assert result.returncode == 0, result.stderr
    assert "https://mem.example.com/mcp" in result.stdout
    assert "TIERMEM_TOKEN" in result.stdout
    assert "TIERMEM_DB_PATH" not in result.stdout


@pytest.mark.parametrize("platform", ("claude", "claude-code"))
def test_init_rejects_claude(platform):
    result = run_cli("init", platform)
    assert result.returncode != 0
    assert "No-Claude" in result.stderr
    assert "LicenseRef-MIT-No-Claude" in result.stderr
    assert "Anthropic" in result.stderr
    assert "```" not in result.stdout


def test_init_list_and_all():
    listed = run_cli("init", "--list")
    assert listed.returncode == 0
    for platform in PLATFORM_ORDER:
        assert platform in listed.stdout
    assert "Claude Code is not supported" in listed.stdout
    assert "claude-code" not in listed.stdout.split("License")[0]

    everything = run_cli("init", "--all")
    assert everything.returncode == 0
    for platform in PLATFORM_ORDER:
        assert PLATFORMS[platform]["label"] in everything.stdout
    assert everything.stdout.count(f"TierMem Core {tiermem.__version__} ->") == len(
        PLATFORM_ORDER
    )


def test_init_unknown_platform_fails():
    result = run_cli("init", "vim")
    assert result.returncode == 2
    assert "Unknown platform" in result.stderr


def test_pack_local_budget_and_guardrail_first(tmp_path):
    db = tmp_path / "pack.db"
    seed(db)
    result = run_cli(
        "pack",
        "--db", str(db),
        "--project", "demo",
        "--agent", "worker",
        "--query", "SQLite WAL writer",
        "--max-items", "2",
        "--max-lines", "10",
        "--max-chars", "600",
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines
    assert len(lines) <= 10
    assert lines[0].startswith("Guardrail[hard]:")
    assert len([line for line in lines if line.startswith("Memory")]) <= 2
    assert len(result.stdout.strip()) <= 600


def test_pack_local_char_budget(tmp_path):
    db = tmp_path / "tiny.db"
    seed(db, count=1)
    result = run_cli(
        "pack",
        "--db", str(db),
        "--project", "demo",
        "--query", "SQLite",
        "--max-items", "0",
        "--max-chars", "80",
    )
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.strip()) <= 80
    assert "Guardrail[hard]" in result.stdout


def test_pack_empty_database_prints_nothing(tmp_path):
    db = tmp_path / "empty.db"
    engine = MemoryEngine(db)
    engine.close()
    result = run_cli("pack", "--db", str(db), "--project", "none", "--query", "anything")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_pack_remote_uses_compile_endpoint(live_server, engine):
    engine.add_guardrail(
        tenant_id="default",
        rule="Never call the notification gateway from tests",
        scope="project",
        project="remote",
        severity="hard",
    )
    for index in range(3):
        engine.remember(
            tenant_id="default",
            project_id="remote",
            agent_id="worker",
            scope="agent",
            text=f"Remote decision {index}: keep single-writer discipline",
            source_ref=f"remote:{index}",
        )
    result = run_cli(
        "pack",
        "--url", live_server,
        "--project", "remote",
        "--agent", "worker",
        "--query", "single-writer",
        "--max-items", "1",
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines[0].startswith("Guardrail[hard]:")
    assert len(lines) <= 10
    assert len([line for line in lines if line.startswith("Memory")]) <= 1


def test_compile_endpoint_accepts_roots_and_mcp_urls():
    assert compile_endpoint("https://mem.example.com") == (
        "https://mem.example.com/api/context/compile"
    )
    assert compile_endpoint("https://mem.example.com/mcp") == (
        "https://mem.example.com/api/context/compile"
    )
    assert compile_endpoint("https://mem.example.com/api/context/compile") == (
        "https://mem.example.com/api/context/compile"
    )
    with pytest.raises(ValueError):
        compile_endpoint("not-a-url")


def test_server_parser_still_available():
    result = run_cli("--help")
    assert result.returncode == 0
    assert "--transport" in result.stdout
    assert "tiermem-core MCP server" in result.stdout


def test_license_metadata_and_readmes_are_consistent():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert project["license"] == "LicenseRef-MIT-No-Claude"
    assert "LICENSE" in project["license-files"]
    assert project["version"] == tiermem.__version__

    license_text = (ROOT / "LICENSE").read_text("utf-8")
    assert license_text.startswith("MIT License with No-Claude Exception")
    assert "SPDX-License-Identifier: LicenseRef-MIT-No-Claude" in license_text
    assert "Permission is hereby granted" in license_text
    assert "Anthropic PBC" in license_text
    assert "Claude Code" in license_text

    for name in ("README.md", "README_CN.md", "README.en.md"):
        text = (ROOT / name).read_text("utf-8")
        assert "```mermaid" in text, name
        assert "LicenseRef-MIT-No-Claude" in text, name
        assert "Single-Writer" in text, name
        assert "tiermem init" in text, name
        assert "tiermem pack" in text, name
        assert "![TierMem Core" not in text, name

    for platform in PLATFORM_ORDER:
        doc = ROOT / "docs" / "integrations" / f"{platform}.md"
        assert doc.is_file(), platform
        body = doc.read_text("utf-8")
        assert "LicenseRef-MIT-No-Claude" in body
        assert "tiermem pack" in body
    index = (ROOT / "docs" / "integrations" / "README.md").read_text("utf-8")
    for platform in PLATFORM_ORDER:
        assert platform in index
