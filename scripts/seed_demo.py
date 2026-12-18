#!/usr/bin/env python3
"""Seed fictional demo data for the TierMem Web UI and MCP trial.

Uses only generic, made-up developer notes. Safe to run repeatedly.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR / "src"))

from tiermem.db import MemoryEngine  # noqa: E402
from tiermem.policies import seed_default_policies  # noqa: E402

DB_PATH = os.environ.get("TIERMEM_DB_PATH", str(APP_DIR / "data" / "tiermem.db"))
TENANT = os.environ.get("TIERMEM_DEFAULT_TENANT", "default")
ACTOR = "seed_demo"

DEMO_MEMORIES = [
    {
        "scope": "global", "project": "", "text": "Prefer concise changelog entries grouped by feature and fix.",
        "tags": ["preference"], "dedupe_key": "demo.preference.changelog",
    },
    {
        "scope": "global", "project": "", "text": "Never commit secrets, tokens, or credentials to version control.",
        "tags": ["rule", "safety"], "dedupe_key": "demo.rule.no-secrets",
    },
    {
        "scope": "project", "project": "aurora-notes",
        "text": "aurora-notes stores notes in a single SQLite file backed by FTS5 search.",
        "tags": ["architecture", "decision"], "dedupe_key": "demo.aurora-notes.storage",
    },
    {
        "scope": "project", "project": "aurora-notes",
        "text": "aurora-notes schedules an online backup snapshot every night.",
        "tags": ["operations"], "dedupe_key": "demo.aurora-notes.backup",
    },
    {
        "scope": "project", "project": "orion-api",
        "text": "orion-api return errors use a stable JSON shape with code and message fields.",
        "tags": ["convention", "api"], "dedupe_key": "demo.orion-api.errors",
    },
    {
        "scope": "agent", "project": "orion-api", "agent": "worker",
        "text": "The worker agent runs read-only verification before requesting a review.",
        "tags": ["workflow"], "dedupe_key": "demo.orion-api.worker",
    },
]

DEMO_EDGES = [
    ("aurora-notes", "depends_on", "sqlite", "aurora-notes depends_on sqlite", "project", "software"),
    ("aurora-notes", "depends_on", "fts5", "aurora-notes depends_on fts5", "project", "software"),
    ("aurora-web", "depends_on", "aurora-notes", "aurora-web depends_on aurora-notes", "project", "project"),
    ("orion-api", "uses", "sqlite", "orion-api uses sqlite", "project", "software"),
]

DEMO_GUARDRAILS = [
    ("global", "", "", "Never store secrets, tokens, or credentials in long-term memory"),
    ("project", "aurora-notes", "", "Keep generated notes source-linked with a stable reference"),
    ("entity", "", "sqlite", "Back up the database before schema or data migrations"),
]

DEMO_CANDIDATE = {
    "scope": "project",
    "project": "orion-api",
    "text": "Consider adding a nightly lint report for orphan entities.",
    "reason": "demo: pending candidate awaiting review",
}


def _edge_exists(engine: MemoryEngine, src: str, relation: str, dst: str) -> bool:
    with engine._lock:
        row = engine._conn.execute(
            "SELECT 1 FROM kg_edges WHERE tenant_id=? AND src_entity=? AND relation=?"
            " AND dst_entity=? AND valid_until IS NULL LIMIT 1",
            (TENANT, src, relation, dst),
        ).fetchone()
    return row is not None


def _guardrail_exists(
    engine: MemoryEngine, scope: str, project: str, entity: str, rule: str
) -> bool:
    with engine._lock:
        row = engine._conn.execute(
            "SELECT 1 FROM guardrails WHERE tenant_id=? AND COALESCE(scope,'')=?"
            " AND COALESCE(project,'')=? AND COALESCE(entity,'')=?"
            " AND rule=? AND COALESCE(status,'active')='active'"
            " AND valid_until IS NULL LIMIT 1",
            (TENANT, scope, project, entity, rule),
        ).fetchone()
    return row is not None


def main() -> dict:
    engine = MemoryEngine(DB_PATH)
    try:
        seeded_policies = seed_default_policies(
            engine, tenant_id=TENANT, actor=ACTOR
        )
        memories = 0
        for spec in DEMO_MEMORIES:
            engine.remember(
                tenant_id=TENANT,
                scope=spec["scope"],
                project_id=spec["project"],
                agent_id=spec.get("agent", ""),
                text=spec["text"],
                tags=spec["tags"],
                dedupe_key=spec["dedupe_key"],
                dedupe=True,
                source_ref="demo:seed",
                actor=ACTOR,
            )
            memories += 1

        edges = 0
        for src, relation, dst, fact, src_kind, dst_kind in DEMO_EDGES:
            if _edge_exists(engine, src, relation, dst):
                continue
            engine.note_fact(
                tenant_id=TENANT,
                project_id="",
                src=src,
                relation=relation,
                dst=dst,
                fact=fact,
                source_ref="demo:seed",
                src_kind=src_kind,
                dst_kind=dst_kind,
                actor=ACTOR,
            )
            edges += 1

        guardrails = 0
        for scope, project, entity, rule in DEMO_GUARDRAILS:
            if _guardrail_exists(engine, scope, project, entity, rule):
                continue
            engine.add_guardrail(
                tenant_id=TENANT,
                rule=rule,
                scope=scope,
                project=project,
                entity=entity,
                severity="hard",
                evidence_ref="demo:seed",
                actor=ACTOR,
            )
            guardrails += 1

        existing_candidates, _total = engine.list_candidates(
            tenant_id=TENANT, status="pending", limit=100
        )
        candidates = 0
        has_candidate = any(
            str((item.get("proposal") or {}).get("text") or "")
            == DEMO_CANDIDATE["text"]
            for item in existing_candidates
        )
        if not has_candidate:
            engine.propose_memory(
                tenant_id=TENANT,
                scope=DEMO_CANDIDATE["scope"],
                project_id=DEMO_CANDIDATE["project"],
                text=DEMO_CANDIDATE["text"],
                reason=DEMO_CANDIDATE["reason"],
                created_by=ACTOR,
                actor=ACTOR,
            )
            candidates = 1

        summary = {
            "ok": True,
            "db_path": DB_PATH,
            "tenant": TENANT,
            "memories_checked": memories,
            "edges_created": edges,
            "guardrails_created": guardrails,
            "candidates_created": candidates,
            "policies_created": seeded_policies.get("created_count", 0),
            "stats": engine.stats(TENANT),
        }
    finally:
        engine.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
