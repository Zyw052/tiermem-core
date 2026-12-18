#!/usr/bin/env python3
"""Idempotently seed TierMem topology (scopes, bindings, KG edges, guardrails).

Reads projects.json read-only and writes via the internal TierMem store.
Safe to run repeatedly: unchanged scopes/bindings/edges/guardrails are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR / "src"))

from tiermem.db import MemoryEngine  # noqa: E402

TENANT = os.environ.get("TIERMEM_DEFAULT_TENANT", "default")
SOURCE_REF = "projects.json"
TOPOLOGY_FILE = os.environ.get(
    "TIERMEM_TOPOLOGY_FILE", str(APP_DIR / "scripts" / "seed_topology.local.json")
)

CORE_EDGES = [
    ("example-app", "depends_on", "tiermem", "example-app depends_on tiermem", "project", "service"),
    ("tiermem", "depends_on", "sqlite", "tiermem depends_on sqlite", "service", "software"),
    ("mem.example.com", "depends_on", "tiermem", "mem.example.com depends_on tiermem", "service", "service"),
]

GUARDRAILS = [
    ("global", "", "",
     "Never store secrets, tokens, or credentials in long-term memory"),
    ("project", "example-app", "",
     "Record durable architecture decisions with a source_ref"),
]


def _load_topology(topology_file: str | Path = TOPOLOGY_FILE):
    edges = list(CORE_EDGES)
    guardrails = list(GUARDRAILS)
    try:
        with open(topology_file, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError:
        return edges, guardrails
    if isinstance(data, dict):
        if isinstance(data.get("core_edges"), list):
            edges = [tuple(item) for item in data["core_edges"]]
        if isinstance(data.get("guardrails"), list):
            guardrails = [tuple(item) for item in data["guardrails"]]
    return edges, guardrails


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Idempotently seed TierMem topology from a generic project board JSON file "
            "({'projects': {...}})."
        ),
        epilog=(
            "Example: python scripts/seed_topology.py "
            "--board-path ./projects.json --db-path ./data/tiermem.db"
        ),
    )
    parser.add_argument(
        "--board-path",
        default=os.environ.get("PROJECTS_JSON") or None,
        help="Path to the project board JSON (or set PROJECTS_JSON).",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("TIERMEM_DB_PATH", str(APP_DIR / "data" / "tiermem.db")),
        help="TierMem SQLite database path (or set TIERMEM_DB_PATH).",
    )
    parser.add_argument(
        "--topology-file",
        default=TOPOLOGY_FILE,
        help="Optional local topology seed JSON (uses built-in examples when absent).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.board_path:
        print(
            "error: missing project board path; pass --board-path PATH or set PROJECTS_JSON.\n"
            "example: python scripts/seed_topology.py --board-path ./projects.json "
            "--db-path ./data/tiermem.db\n"
            'expected JSON shape: {"projects": {"<id>": {"status": "active", ...}}}',
            file=sys.stderr,
        )
        return 2
    board_path = Path(args.board_path).expanduser()
    if not board_path.is_file():
        print(
            f"error: project board file not found: {board_path}\n"
            "example: python scripts/seed_topology.py --board-path ./projects.json "
            "--db-path ./data/tiermem.db",
            file=sys.stderr,
        )
        return 2
    try:
        board = json.loads(board_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"error: cannot read project board {board_path}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(board, dict) or not isinstance(board.get("projects"), dict):
        print(
            f"error: project board {board_path} must be a JSON object with a 'projects' object",
            file=sys.stderr,
        )
        return 2
    core_edges, guardrails = _load_topology(args.topology_file)
    projects = board.get("projects") or {}
    engine = MemoryEngine(args.db_path)
    conn = engine._conn
    stats = {
        "scopes_created": 0,
        "scopes_updated": 0,
        "bindings_created": 0,
        "bindings_updated": 0,
        "edges_created": 0,
        "guardrails_created": 0,
    }

    edges: list[tuple[str, str, str, str, str, str]] = []

    for pid, proj in sorted(projects.items()):
        status = str(proj.get("status") or "").strip().lower()
        if status not in {"active", "blocked"}:
            continue
        repo = str(proj.get("repo") or "").strip()
        verified = bool(repo) and os.path.isdir(repo)
        if verified:
            title = str(proj.get("title") or pid).strip()[:500] or pid
            summary = str(proj.get("current_state") or "").strip()[:2000]
            refs = [repo]
            existing = engine.get_scope(pid)
            if existing is None:
                engine.upsert_scope(
                    scope_id=pid, title=title, summary=summary,
                    parent_scope_id="", context_refs=refs,
                    tenant_id=TENANT, actor="seed_topology",
                )
                stats["scopes_created"] += 1
            elif (
                existing["title"] != title
                or existing["summary"] != summary
                or existing["context_refs"] != refs
            ):
                engine.upsert_scope(
                    scope_id=pid, title=title, summary=summary,
                    parent_scope_id=existing.get("parent_scope_id") or "",
                    context_refs=refs, tenant_id=TENANT, actor="seed_topology",
                )
                stats["scopes_updated"] += 1
            with engine._lock:
                binding = conn.execute(
                    "SELECT * FROM scope_bindings WHERE integration=? AND kind=? AND external_id=?",
                    ("dispatch", "cwd", repo),
                ).fetchone()
            if binding is None:
                engine.upsert_binding(
                    integration="dispatch", kind="cwd", external_id=repo,
                    scope_id=pid, tenant_id=TENANT, actor="seed_topology",
                )
                stats["bindings_created"] += 1
            elif str(binding["scope_id"]) != pid:
                engine.upsert_binding(
                    integration="dispatch", kind="cwd", external_id=repo,
                    scope_id=pid, tenant_id=TENANT, actor="seed_topology",
                )
                stats["bindings_updated"] += 1

        host = str(proj.get("host") or "").strip()
        if host:
            edges.append((
                pid, "hosted_on", host,
                f"{pid} hosted_on {host}", "project", "host",
            ))
        memo_id = proj.get("kb_memo_id")
        if memo_id:
            dst = f"edgeever:{str(memo_id).strip()}"
            edges.append((
                pid, "doc_at", dst,
                f"{pid} doc_at {dst}", "project", "document",
            ))

    edges.extend(core_edges)

    for src, relation, dst, fact, src_kind, dst_kind in edges:
        src_n = src.strip().lower()
        dst_n = dst.strip().lower()
        rel_n = relation.strip().lower()
        with engine._lock:
            row = conn.execute(
                "SELECT rowid, fact FROM kg_edges WHERE tenant_id=? AND src_entity=?"
                " AND relation=? AND dst_entity=? AND valid_until IS NULL LIMIT 1",
                (TENANT, src_n, rel_n, dst_n),
            ).fetchone()
        if row is not None and str(row["fact"] or "") == fact:
            continue
        engine.note_fact(
            tenant_id=TENANT,
            project_id="",
            src=src_n,
            relation=rel_n,
            dst=dst_n,
            fact=fact,
            source_ref=SOURCE_REF,
            confidence=0.9,
            src_kind=src_kind,
            dst_kind=dst_kind,
            actor="seed_topology",
        )
        stats["edges_created"] += 1

    for scope, project, entity, rule in guardrails:
        with engine._lock:
            row = conn.execute(
                "SELECT id FROM guardrails WHERE tenant_id=? AND COALESCE(scope,'')=?"
                " AND COALESCE(project,'')=? AND COALESCE(entity,'')=? AND rule=?"
                " AND COALESCE(status,'active')='active' AND valid_until IS NULL LIMIT 1",
                (TENANT, scope, project, entity, rule),
            ).fetchone()
        if row is not None:
            continue
        engine.add_guardrail(
            tenant_id=TENANT,
            rule=rule,
            scope=scope,
            project=project,
            entity=entity,
            severity="hard",
            evidence_ref="seed_topology",
            actor="seed_topology",
        )
        stats["guardrails_created"] += 1

    with engine._lock:
        counts = {
            "scopes": int(conn.execute("SELECT COUNT(1) FROM scopes").fetchone()[0]),
            "scope_bindings": int(conn.execute("SELECT COUNT(1) FROM scope_bindings").fetchone()[0]),
            "kg_entities": int(conn.execute("SELECT COUNT(1) FROM kg_entities").fetchone()[0]),
            "kg_edges_active": int(conn.execute(
                "SELECT COUNT(1) FROM kg_edges WHERE valid_until IS NULL"
            ).fetchone()[0]),
            "kg_edges_total": int(conn.execute("SELECT COUNT(1) FROM kg_edges").fetchone()[0]),
            "guardrails_active": int(conn.execute(
                "SELECT COUNT(1) FROM guardrails WHERE status='active' AND valid_until IS NULL"
            ).fetchone()[0]),
            "guardrails_total": int(conn.execute("SELECT COUNT(1) FROM guardrails").fetchone()[0]),
        }
    print(json.dumps({"ok": True, "changes": stats, "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
