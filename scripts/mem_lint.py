#!/usr/bin/env python3
"""Compact TierMem anti-rot lint + projects.json topology drift summary (<=25 lines)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = os.environ.get("TIERMEM_URL", "http://127.0.0.1:8765").rstrip("/")
ENV_FILE = os.environ.get("TIERMEM_ENV_FILE", "")
PROJECTS_JSON = os.environ.get("PROJECTS_JSON", "")


def _read_token() -> str:
    if os.environ.get("TIERMEM_TOKEN"):
        return os.environ["TIERMEM_TOKEN"].strip()
    if not ENV_FILE:
        return ""
    try:
        for line in Path(ENV_FILE).read_text("utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "TIERMEM_TOKENS":
                value = value.strip().strip('"').strip("'")
                first = value.split(",")[0].strip()
                return first.split(":")[0].strip()
    except OSError:
        pass
    return ""


def _get(path: str, token: str) -> dict:
    req = urllib.request.Request(BASE + path, headers={"Accept": "application/json"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compact TierMem anti-rot lint plus project board topology drift summary "
            "(<=25 lines)."
        ),
        epilog=(
            "Example: TIERMEM_TOKEN=... python scripts/mem_lint.py "
            "--board-path ./projects.json"
        ),
    )
    parser.add_argument(
        "--board-path",
        default=PROJECTS_JSON or None,
        help="Path to the project board JSON (or set PROJECTS_JSON).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    board_path = args.board_path
    if not board_path:
        print(
            "TIERMEM LINT ERROR: missing project board path; pass --board-path PATH "
            "or set PROJECTS_JSON (example: --board-path ./projects.json).",
            file=sys.stderr,
        )
        return 2
    try:
        board = json.loads(Path(board_path).expanduser().read_text(encoding="utf-8"))
        projects = board.get("projects") or {}
        if not isinstance(projects, dict):
            raise ValueError("'projects' must be a JSON object")
    except Exception as exc:  # noqa: BLE001
        print(f"TIERMEM LINT ERROR: project board unreadable: {exc}", file=sys.stderr)
        print(
            "example: python scripts/mem_lint.py --board-path ./projects.json",
            file=sys.stderr,
        )
        return 2

    token = _read_token()
    try:
        lint = _get("/api/lint", token)
        bindings = _get("/api/bindings?limit=1000", token)
        graph = _get("/api/graph", token)
    except Exception as exc:  # noqa: BLE001
        print(f"TIERMEM LINT ERROR: {type(exc).__name__}: {exc}")
        return 1

    binding_list = bindings.get("bindings") or []
    binding_repos = {str(b.get("external_id") or "") for b in binding_list}
    binding_scopes = {str(b.get("scope_id") or "") for b in binding_list}
    graph_nodes = {str(n.get("canonical_key") or "") for n in (graph.get("nodes") or [])}
    graph_edges = graph.get("edges") or []
    doc_targets = {
        str(e.get("dst_entity") or "")
        for e in graph_edges
        if str(e.get("relation") or "") == "doc_at"
    }
    stats = graph.get("stats") or {}
    guards = graph.get("guardrail_counts") or {}

    active_with_repo = []
    for pid, proj in sorted(projects.items()):
        if str(proj.get("status") or "").lower() not in {"active", "blocked"}:
            continue
        repo = str(proj.get("repo") or "").strip()
        if not repo or not os.path.isdir(repo):
            continue
        active_with_repo.append((pid, repo, proj))

    missing_binding = []
    missing_entity = []
    missing_doc = []
    for pid, repo, proj in active_with_repo:
        if repo not in binding_repos or pid not in binding_scopes:
            missing_binding.append(pid)
        if pid.lower() not in graph_nodes:
            missing_entity.append(pid)
        memo = proj.get("kb_memo_id")
        if memo and f"edgeever:{str(memo).strip().lower()}" not in doc_targets:
            missing_doc.append(pid)

    lines: list[str] = []
    lines.append(
        "TierMem Health " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )
    lines.append(
        f"lint: orphan_entities={lint.get('orphan_entity_count', 0)} "
        f"long_prose={lint.get('long_prose_memory_count', 0)} "
        f"missing_source_ref={lint.get('missing_source_ref_count', 0)} "
        f"stale_guardrails={lint.get('stale_guardrail_count', 0)} "
        f"dup_entity={lint.get('duplicate_entity_candidate_count', 0)}"
    )
    lines.append(
        f"graph: nodes={stats.get('node_count', len(graph_nodes))} "
        f"edges={stats.get('edge_count', len(graph_edges))} "
        f"active_edges={stats.get('active_edge_count', 0)} "
        f"guardrails={stats.get('active_guardrail_count', guards.get('active', 0))}"
    )
    lines.append(
        f"bindings: total={len(binding_list)} repos={len(binding_repos)}"
    )
    lines.append(
        f"board: active_with_repo={len(active_with_repo)} "
        f"missing_binding={len(missing_binding)} "
        f"missing_entity={len(missing_entity)} "
        f"missing_doc_edge={len(missing_doc)}"
    )
    drift = bool(missing_binding or missing_entity or missing_doc)
    lines.append("drift: " + ("FOUND" if drift else "OK"))
    for label, items in (
        ("missing_binding", missing_binding),
        ("missing_entity", missing_entity),
        ("missing_doc_edge", missing_doc),
    ):
        if items:
            lines.append(f"  {label}: " + ", ".join(items[:8]))
    orphan_sample = [str(e.get("canonical_key")) for e in (lint.get("orphan_entities") or [])[:5]]
    if orphan_sample:
        lines.append("orphan_sample: " + ", ".join(orphan_sample))
    if lint.get("long_prose_memory_count", 0):
        lines.append(
            "long_prose_ids: "
            + ", ".join((lint.get("long_prose_memories") or {}).get("sample_ids", [])[:5])
        )
    print("\n".join(lines[:25]))
    return 0


if __name__ == "__main__":
    sys.exit(main())