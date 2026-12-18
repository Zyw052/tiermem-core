"""End-to-end MCP stdio transport over a real subprocess."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXPECTED = {
    "remember", "recall", "forget", "profile", "list", "ingest_turn",
    "propose_memory", "list_candidates", "review_candidate",
    "note_fact", "kg_impact", "add_guardrail", "guardrail_check",
}


def _messages():
    return [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "tiermem-pytest", "version": "1.0.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "profile", "arguments": {}}},
    ]


def test_stdio_initialize_and_tools_list(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["TIERMEM_DATA_DIR"] = str(tmp_path / "data")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tiermem",
            "--transport",
            "stdio",
            "--data-dir",
            str(tmp_path / "data"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    readers = [
        threading.Thread(target=lambda: stdout_lines.extend(proc.stdout), daemon=True),
        threading.Thread(target=lambda: stderr_lines.extend(proc.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()

    try:
        for msg in _messages():
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()

        responses: dict[int, dict] = {}
        deadline = time.time() + 20.0
        while time.time() < deadline:
            for line in list(stdout_lines):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and "id" in item:
                    responses[item["id"]] = item
            if {1, 2, 3} <= responses.keys():
                break
            time.sleep(0.02)
        proc.stdin.close()
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode == 0, "".join(stderr_lines)
    assert set(responses) >= {1, 2, 3}

    init = responses[1]["result"]
    assert "protocolVersion" in init
    assert init["serverInfo"]["name"] == "tiermem-core"

    tools = responses[2]["result"]["tools"]
    assert {tool["name"] for tool in tools} == EXPECTED

    profile = responses[3]["result"]
    structured = profile.get("structuredContent") or {}
    assert structured.get("ok") is True
    assert structured.get("version")
