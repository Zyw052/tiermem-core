"""Non-destructive generic policy seeding for local installations."""
from __future__ import annotations

import argparse
import json
from typing import Any

from .config import Config
from .db import MemoryEngine

DEFAULT_SCOPES: tuple[dict[str, Any], ...] = (
    {
        "scope_id": "global", "title": "Global",
        "summary": "Facts and decisions shared across the tenant.",
    },
    {
        "scope_id": "project", "title": "Project",
        "summary": "Facts and procedures shared within one project.",
    },
    {
        "scope_id": "agent", "title": "Agent",
        "summary": "Facts and procedures selected for one agent role.",
    },
)

DEFAULT_LOADOUTS: tuple[dict[str, Any], ...] = (
    {
        "agent_id": "cto", "role": "admin",
        "scopes": ["global", "project", "agent"], "max_layer": "L3",
        "max_items": 12, "max_chars": 8000,
        "read_only": False, "can_propose": True,
    },
    {
        "agent_id": "assistant", "role": "assistant",
        "scopes": ["global", "project", "agent"], "max_layer": "L2",
        "max_items": 8, "max_chars": 4000,
        "read_only": False, "can_propose": True,
    },
    {
        "agent_id": "worker", "role": "worker",
        "scopes": ["global", "project", "agent"], "max_layer": "L2",
        "max_items": 6, "max_chars": 3000,
        "read_only": True, "can_propose": True,
    },
    {
        "agent_id": "reader", "role": "reader",
        "scopes": ["global", "project"], "max_layer": "L1",
        "max_items": 4, "max_chars": 2000,
        "read_only": True, "can_propose": False,
    },
)


def seed_default_policies(
    engine: MemoryEngine, *, tenant_id: str = "default", actor: str = "system",
) -> dict[str, Any]:
    """Create missing generic policies, preserving every existing definition.

    Repeating the operation performs no writes and leaves policy versions
    unchanged, making it safe for installation and repair flows.
    """
    created_scopes: list[str] = []
    existing_scopes: list[str] = []
    created_loadouts: list[str] = []
    existing_loadouts: list[str] = []
    for spec in DEFAULT_SCOPES:
        scope_id = spec["scope_id"]
        if engine.get_scope(scope_id) is not None:
            existing_scopes.append(scope_id)
            continue
        engine.upsert_scope(
            **spec, context_refs=[], tenant_id=tenant_id, actor=actor,
        )
        created_scopes.append(scope_id)
    for spec in DEFAULT_LOADOUTS:
        agent_id = spec["agent_id"]
        if engine.get_loadout(agent_id) is not None:
            existing_loadouts.append(agent_id)
            continue
        engine.upsert_loadout(
            **spec, tenant_id=tenant_id, actor=actor,
        )
        created_loadouts.append(agent_id)
    return {
        "ok": True,
        "created_scopes": created_scopes,
        "existing_scopes": existing_scopes,
        "created_loadouts": created_loadouts,
        "existing_loadouts": existing_loadouts,
        "created_count": len(created_scopes) + len(created_loadouts),
        "existing_count": len(existing_scopes) + len(existing_loadouts),
        "scopes": engine.list_scopes(),
        "loadouts": engine.list_loadouts(),
    }


def main() -> None:
    """CLI entry point for ``tiermem-seed-policies`` and ``python -m``."""
    parser = argparse.ArgumentParser(description="Seed missing generic TierMem policies")
    parser.add_argument("--db-path", default=None, help="override the configured SQLite path")
    parser.add_argument("--tenant", default=None, help="audit tenant (default: configured tenant)")
    args = parser.parse_args()
    config = Config.load()
    engine = MemoryEngine(args.db_path or config.db_path)
    try:
        result = seed_default_policies(
            engine, tenant_id=args.tenant or config.default_tenant,
        )
    finally:
        engine.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
