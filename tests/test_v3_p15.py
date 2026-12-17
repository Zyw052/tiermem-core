"""v3 P1.5 and lightweight P2: local maintenance, drafts and policy seeds."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tiermem.config import Config
from tiermem.db import MemoryEngine
from tiermem.export_view import resolve_db_path
from tiermem.maintenance import consolidate_preview, render_skill_draft
from tiermem.policies import seed_default_policies


def _add(engine: MemoryEngine, text: str, **kwargs) -> str:
    return engine.remember(
        tenant_id=kwargs.pop("tenant_id", "t"),
        project_id=kwargs.pop("project_id", "p"),
        agent_id=kwargs.pop("agent_id", "worker"),
        scope=kwargs.pop("scope", "global"),
        text=text, dedupe=False, **kwargs,
    )["id"]


def test_export_view_uses_configured_path_and_shadow_default(tmp_path, monkeypatch):
    configured = tmp_path / "configured" / "memory.db"
    monkeypatch.setenv("TIERMEM_DB_PATH", str(configured))
    assert resolve_db_path() == configured
    explicit = tmp_path / "explicit.db"
    assert resolve_db_path(str(explicit)) == explicit

    monkeypatch.delenv("TIERMEM_DB_PATH")
    monkeypatch.setenv("TIERMEM_DATA_DIR", str(tmp_path / "data-dir"))
    assert resolve_db_path() == tmp_path / "data-dir" / "tiermem.db"
    assert Config.load(root=tmp_path, data_dir=tmp_path / "empty", env={}).v3_acl_mode == "shadow"


def test_zero_llm_consolidate_preview_and_idempotent_candidates(tmp_path):
    engine = MemoryEngine(tmp_path / "maintenance.db")
    now = time.time()
    try:
        first = _add(engine, "Review the cache policy before a deployment.")
        _add(engine, "Review the cache policy before a deployment.")
        _add(engine, "Review the cache policy before every deployment.")
        blue = _add(engine, "Runtime mode is blue.")
        green = _add(engine, "Runtime mode is green.")
        stale = _add(engine, "Revalidate the old backup procedure.")
        expired = _add(engine, "Expire this short-lived operational note.", ttl_days=1)
        with engine._lock, engine._conn:
            engine._conn.execute(
                "UPDATE memory SET entity='runtime', attr='mode', val='blue' WHERE id=?",
                (blue,),
            )
            engine._conn.execute(
                "UPDATE memory SET entity='runtime', attr='mode', val='green' WHERE id=?",
                (green,),
            )
            engine._conn.execute(
                "UPDATE memory SET created_at=?, updated_at=? WHERE id=?",
                (now - 120 * 86400, now - 120 * 86400, stale),
            )
            engine._conn.execute(
                "UPDATE memory SET created_at=?, valid_from=? WHERE id=?",
                (now - 10 * 86400, now - 10 * 86400, expired),
            )
            before = engine._conn.execute("SELECT COUNT(1) FROM memory").fetchone()[0]

        preview = consolidate_preview(
            engine, tenant_id="t", stale_days=30,
            near_duplicate_threshold=0.85, now=now,
        )
        assert preview["ok"] is True
        assert preview["rule_engine"] == "zero-llm-v1"
        assert preview["live_memory_modified"] is False
        assert {"duplicate", "near_duplicate", "conflict", "stale", "expired"} <= set(
            preview["counts"]
        )
        assert preview["candidate_generation"]["requested"] is False
        assert engine.list_candidates(tenant_id="t", status="all")[1] == 0
        duplicate = next(item for item in preview["findings"] if item["kind"] == "duplicate")
        assert first in duplicate["memory_ids"]

        generated = consolidate_preview(
            engine, tenant_id="t", stale_days=30,
            near_duplicate_threshold=0.85, generate_candidates=True, now=now,
        )
        created = generated["candidate_generation"]["created"]
        assert created == len(preview["findings"])
        assert generated["candidate_generation"]["candidate_ids"]
        assert engine.list_candidates(tenant_id="t", status="pending")[1] == created

        repeated = consolidate_preview(
            engine, tenant_id="t", stale_days=30,
            near_duplicate_threshold=0.85, generate_candidates=True, now=now,
        )
        assert repeated["candidate_generation"]["created"] == 0
        assert repeated["candidate_generation"]["skipped_existing"] == created
        assert engine.list_candidates(tenant_id="t", status="all")[1] == created
        with engine._lock:
            after = engine._conn.execute("SELECT COUNT(1) FROM memory").fetchone()[0]
        assert after == before
    finally:
        engine.close()


def test_skill_draft_from_ids_and_tags_has_no_disk_side_effects(tmp_path):
    db = tmp_path / "skill.db"
    engine = MemoryEngine(db)
    try:
        decision = _add(
            engine, "Use a checked backup before changing the memory schema.",
            tags="deployment,decision",
        )
        _add(
            engine, "Keep the service offline until the restored snapshot passes checks.",
            tags="deployment,guardrail",
        )
        other = _add(engine, "Unrelated lunch preference.", tags="personal")
        before = {path.name for path in tmp_path.iterdir()}

        by_id = render_skill_draft(
            engine, tenant_id="t", memory_ids=[decision], title="Safe Schema Change",
        )
        assert by_id.startswith("# Skill: Safe Schema Change")
        assert decision in by_id and "## Decision rules" in by_id
        assert other not in by_id

        by_tags = render_skill_draft(engine, tenant_id="t", tags=["deployment"])
        assert "## Decision rules" in by_tags
        assert "## Guardrails" in by_tags
        assert "## Verification checklist" in by_tags
        assert "Unrelated lunch" not in by_tags
        assert {path.name for path in tmp_path.iterdir()} == before
    finally:
        engine.close()


def test_policy_seed_is_idempotent_and_cli_works(tmp_path):
    db = tmp_path / "policies.db"
    engine = MemoryEngine(db)
    try:
        first = seed_default_policies(engine, tenant_id="t")
        assert first["created_count"] == 7
        assert {item["scope_id"] for item in first["scopes"]} == {"global", "project", "agent"}
        assert {item["agent_id"] for item in first["loadouts"]} == {
            "cto", "assistant", "worker", "reader",
        }
        engine.upsert_loadout(agent_id="reader", max_items=9, tenant_id="t", actor="test")
        versions = {
            item["agent_id"]: item["version"] for item in engine.list_loadouts()
        }
        second = seed_default_policies(engine, tenant_id="t")
        assert second["created_count"] == 0
        assert second["existing_count"] == 7
        assert engine.get_loadout("reader")["max_items"] == 9
        assert {
            item["agent_id"]: item["version"] for item in engine.list_loadouts()
        } == versions
    finally:
        engine.close()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    command = [
        sys.executable, "-m", "tiermem.policies", "--db-path", str(db),
        "--tenant", "t",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["created_count"] == 0


def test_progressive_recall_item_and_char_budgets(tmp_path):
    engine = MemoryEngine(tmp_path / "budget-p15.db", acl_mode="shadow")
    try:
        engine.upsert_loadout(
            agent_id="reader", scopes=["global"], max_items=3,
            max_chars=30, read_only=False,
        )
        for index in range(5):
            _add(engine, f"budget item {index}", agent_id="reader")
        result = engine.search_detailed(
            tenant_id="t", agent_id="reader", acl_agent_id="reader",
            scope="global", query="budget", limit=5, max_items=4, max_chars=100,
        )
        assert len(result["hits"]) == 2
        assert result["budget"]["max_items"] == 3
        assert result["budget"]["max_chars"] == 30
        assert result["budget"]["used_chars"] <= 30
        assert result["filtered_out"]["budget_items"] == 2
        assert result["filtered_out"]["budget_chars"] == 1

        narrower = engine.search_detailed(
            tenant_id="t", agent_id="reader", acl_agent_id="reader",
            scope="global", query="budget", limit=5, max_items=2, max_chars=14,
        )
        assert len(narrower["hits"]) == 1
        assert narrower["budget"]["item_source"] == "request"
        assert narrower["budget"]["char_source"] == "request"
    finally:
        engine.close()


async def test_consolidate_and_skill_http_endpoints(local_client, engine):
    first = _add(engine, "HTTP duplicate maintenance fact.", tenant_id="default")
    _add(engine, "HTTP duplicate maintenance fact.", tenant_id="default")
    skill = _add(
        engine, "Validate the HTTP draft before publishing it.",
        tenant_id="default", tags="http,decision",
    )
    async with local_client() as client:
        preview = await client.get("/v1/consolidate/preview")
        assert preview.status_code == 200
        assert preview.json()["rule_engine"] == "zero-llm-v1"
        assert preview.json()["counts"]["duplicate"] >= 1

        generated = await client.post(
            "/v1/consolidate/preview", json={"generate_candidates": True},
        )
        assert generated.status_code == 200
        assert generated.json()["candidate_generation"]["created"] >= 1
        repeated = await client.post(
            "/v1/consolidate/preview", json={"generate_candidates": True},
        )
        assert repeated.status_code == 200
        assert repeated.json()["candidate_generation"]["created"] == 0

        draft = await client.post(
            "/v1/skills/draft",
            json={"memory_ids": [skill], "title": "HTTP Validation"},
        )
        assert draft.status_code == 200
        assert draft.headers["content-type"].startswith("text/markdown")
        assert draft.text.startswith("# Skill: HTTP Validation")
        assert skill in draft.text
        assert first not in draft.text

        empty = await client.post("/v1/skills/draft", json={})
        assert empty.status_code == 400
