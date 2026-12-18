"""v2.1 Glass-Box: atomic slots + source_ref, mutation_log, explainable recall, export view."""
from __future__ import annotations

import sqlite3
import time


def _active_slot_count(engine, tenant: str, scope: str, entity: str, attr: str) -> int:
    with engine._lock:
        return int(engine._conn.execute(
            "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND scope=? AND entity=?"
            " AND attr=? AND deleted=0 AND valid_until IS NULL AND COALESCE(archived,0)=0",
            (tenant, scope, entity, attr),
        ).fetchone()[0])


# ------------------------------------------------------------------ migration
def test_v21_schema_columns_index_and_mutation_log(engine):
    with engine._lock:
        cols = {r[1] for r in engine._conn.execute("PRAGMA table_info(memory)")}
        idx = {r[0] for r in engine._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memory'")}
        tables = {r[0] for r in engine._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        mcols = [r[1] for r in engine._conn.execute("PRAGMA table_info(mutation_log)")]
    for col in ("entity", "attr", "val", "source_ref"):
        assert col in cols, col
    assert "idx_memories_entity_attr" in idx
    assert "mutation_log" in tables
    assert mcols == ["id", "ts", "action", "record_id", "old_id", "actor",
                     "entity", "attr", "old_val", "new_val", "reason", "source_ref",
                     "tenant_id"]


# --------------------------------------------------------------- atomic slots
def test_entity_attr_cross_project_auto_supersede(engine):
    first = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="example host specification is two cores", entity="example-arm-main",
        attr="spec", val="2C/12G", source_ref="memo_a",
    )
    second = engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="example host specification is four cores", entity="example-arm-main",
        attr="spec", val="4C/24G", source_ref="memo_b",
    )
    assert first["id"] != second["id"]
    assert second["supersedes_id"] == first["id"] or second["superseded_id"] == first["id"]
    assert second["entity"] == "example-arm-main" and second["val"] == "4C/24G"
    assert second["source_ref"] == "memo_b" and second["orphan_source"] is False
    assert engine.get(first["id"], tenant_id="t")["valid_until"] is not None
    new = engine.get(second["id"], tenant_id="t")
    assert new["valid_until"] is None and new["supersedes_id"] == first["id"]
    assert new["entity"] == "example-arm-main" and new["attr"] == "spec"
    assert new["val"] == "4C/24G" and new["source_ref"] == "memo_b"
    assert _active_slot_count(engine, "t", "global", "example-arm-main", "spec") == 1
    facts = engine.active_structured_facts("t")
    slot_facts = [f for f in facts if f["entity"] == "example-arm-main" and f["attr"] == "spec"]
    assert len(slot_facts) == 1 and slot_facts[0]["id"] == second["id"]
    hits = engine.search(tenant_id="t", scope="agent", query="example host specification")
    hit_ids = [h["id"] for h in hits]
    assert first["id"] not in hit_ids and second["id"] in hit_ids


def test_entity_attr_unchanged_is_update_not_duplicate(engine):
    first = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="slot unchanged wording about otters", entity="host-x",
        attr="spec", val="1C", source_ref="memo_a",
    )
    second = engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="slot unchanged wording about otters", entity="host-x",
        attr="spec", val="1C", source_ref="memo_a",
    )
    assert second["id"] == first["id"] and second["action"] == "updated"
    assert _active_slot_count(engine, "t", "global", "host-x", "spec") == 1


def test_different_scope_does_not_supersede(engine):
    engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="global",
        text="scoped slot global wording alpha", entity="host-y",
        attr="spec", val="G1", source_ref="memo_a",
    )
    other = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="agent",
        text="scoped slot agent wording beta", entity="host-y",
        attr="spec", val="A1", source_ref="memo_b",
    )
    assert other["supersedes_id"] is None
    assert _active_slot_count(engine, "t", "global", "host-y", "spec") == 1
    assert _active_slot_count(engine, "t", "agent", "host-y", "spec") == 1


# ---------------------------------------------------------------- provenance
def test_orphan_source_tagging(engine):
    rid = engine.remember(
        tenant_id="t", scope="global", text="orphan provenance note about badgers",
    )["id"]
    item = engine.get(rid, tenant_id="t")
    assert item["source_ref"] == "" and item["meta"].get("orphan_source") is True
    rid2 = engine.remember(
        tenant_id="t", scope="global", text="sourced provenance note about badgers",
        source_ref="memo_123",
    )["id"]
    item2 = engine.get(rid2, tenant_id="t")
    assert item2["source_ref"] == "memo_123"
    assert item2["meta"].get("orphan_source") is not True
    assert engine.orphan_source_count("t") >= 1


def test_update_structured_fields_clean_update(engine):
    rid = engine.remember(
        tenant_id="t", scope="global", text="exemplar row text stays intact here",
    )["id"]
    before = engine.list_mutations(limit=500)
    updated = engine.update_structured_fields(
        rid, tenant_id="t", entity="example-arm-main", attr="spec",
        val="4C/24G/150G ARM64", source_ref="memo_9a9991e3", actor="tester",
        reason="glassbox_exemplar",
    )
    assert updated is not None
    assert updated["text"] == "exemplar row text stays intact here"
    assert updated["entity"] == "example-arm-main" and updated["val"] == "4C/24G/150G ARM64"
    assert updated["source_ref"] == "memo_9a9991e3"
    assert updated["meta"].get("orphan_source") is not True
    after = engine.list_mutations(limit=500)
    assert len(after) == len(before) + 1
    assert after[0]["action"] == "update" and after[0]["record_id"] == rid
    assert after[0]["reason"] == "glassbox_exemplar"
    assert engine.update_structured_fields("missing-id", tenant_id="t", entity="x") is None


# -------------------------------------------------------------- mutation_log
def test_mutation_log_on_insert_supersede_update_forget_gc(engine):
    a = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="mutation slot first wording about foxes", entity="host-m",
        attr="spec", val="V1", source_ref="memo_1",
    )["id"]
    b = engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="mutation slot second wording about foxes", entity="host-m",
        attr="spec", val="V2", source_ref="memo_2",
    )["id"]
    engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="mutation slot second wording about foxes", entity="host-m",
        attr="spec", val="V2", source_ref="memo_2",
    )
    actions = [m["action"] for m in engine.list_mutations(limit=500)]
    assert "insert" in actions and "supersede" in actions and "update" in actions
    sup = [m for m in engine.list_mutations(limit=500) if m["action"] == "supersede"]
    assert any(m["record_id"] == a and m["old_val"] == "V1" and m["new_val"] == "V2"
               and m["entity"] == "host-m" and m["attr"] == "spec"
               and m["source_ref"] == "memo_2" for m in sup)

    assert engine.delete(tenant_id="t", record_id=b) == 1
    assert any(m["action"] == "delete" and m["record_id"] == b
               for m in engine.list_mutations(limit=500))

    now = time.time()
    ttl_id = engine.remember(
        tenant_id="t", scope="global", text="mutation gc ttl zebra wording",
        ttl_days=1, importance=0.9, dedupe_key="v21.gc.ttl",
    )["id"]
    arch_id = engine.remember(
        tenant_id="t", scope="global", text="mutation gc archive yodel wording",
        importance=0.2, dedupe_key="v21.gc.arch",
    )["id"]
    with engine._lock, engine._conn:
        engine._conn.execute(
            "UPDATE memory SET created_at=?, valid_from=? WHERE id=?",
            (now - 2 * 86400, now - 2 * 86400, ttl_id),
        )
        engine._conn.execute(
            "UPDATE memory SET created_at=?, last_accessed_at=NULL WHERE id=?",
            (now - 200 * 86400, arch_id),
        )
    before = len(engine.list_mutations(limit=500))
    engine.gc(dry_run=True)
    assert len(engine.list_mutations(limit=500)) == before  # dry-run logs nothing
    engine.gc(dry_run=False)
    muts = engine.list_mutations(limit=500)
    assert any(m["action"] == "expire" and m["record_id"] == ttl_id for m in muts)
    assert any(m["action"] == "archive" and m["record_id"] == arch_id for m in muts)


# --------------------------------------------------------- explainable recall
def test_recall_score_breakdown_and_filtered_out(engine):
    first = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="explainable quasar nebula first wording", entity="host-e",
        attr="spec", val="E1", source_ref="memo_1",
    )["id"]
    second = engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="explainable quasar nebula second wording", entity="host-e",
        attr="spec", val="E2", source_ref="memo_2",
    )["id"]
    arch = engine.remember(
        tenant_id="t", scope="global", text="explainable quasar archived wording",
        dedupe_key="v21.explain.arch",
    )["id"]
    with engine._lock, engine._conn:
        engine._conn.execute("UPDATE memory SET archived=1 WHERE id=?", (arch,))

    hits, filtered = engine.recall_with_explanation(
        tenant_id="t", scope="agent", query="explainable quasar nebula", limit=10,
    )
    assert hits and second in [h["id"] for h in hits] and first not in [h["id"] for h in hits]
    for h in hits:
        bd = h["score_breakdown"]
        assert set(bd) == {"lex", "cos", "decay", "importance", "access_boost", "kg_boost"}
        for v in bd.values():
            assert v == round(float(v), 4)
    assert filtered["superseded_or_expired"] >= 1
    assert filtered["archived"] >= 1
    _hist_hits, hist_filtered = engine.recall_with_explanation(
        tenant_id="t", scope="agent", query="explainable quasar nebula",
        include_historical=True, limit=10,
    )
    assert hist_filtered == {"superseded_or_expired": 0, "archived": 0}
    # Plain search/recall hits also carry the breakdown (backwards compatible list).
    plain = engine.search(tenant_id="t", scope="agent", query="explainable quasar")
    assert plain and "score_breakdown" in plain[0]


# ---------------------------------------------------------------- export view
def test_export_view_markdown_rendering(engine):
    from tiermem.export_view import render_view_markdown

    engine.remember(
        tenant_id="t", scope="global", text="export view exemplar wording",
        entity="example-arm-main", attr="spec", val="4C/24G/150G ARM64",
        source_ref="memo_9a9991e3",
    )
    engine.remember(
        tenant_id="t", scope="global", text="export view orphan wording here",
    )
    md = render_view_markdown(engine, tenant_id="t", since_days=7)
    assert md.startswith("# TierMem Glass-Box View")
    assert "## Active Structured Facts" in md
    assert "| entity | attr | val | imp | source_ref |" in md
    assert "example-arm-main" in md and "4C/24G/150G ARM64" in md and "memo_9a9991e3" in md
    assert "## Recent 7-Day Mutation Diff" in md
    assert "| action | ts | entity.attr | old->new | source_ref |" in md
    assert "insert" in md
    assert "## Orphan-Source Summary" in md
    assert "Orphan-source" in md


def test_export_view_escapes_pipes(engine):
    from tiermem.export_view import render_view_markdown

    engine.remember(
        tenant_id="t", scope="global", text="pipe escape wording sample",
        entity="host|pipe", attr="spec", val="a|b", source_ref="memo_p",
    )
    md = render_view_markdown(engine, tenant_id="t", since_days=7)
    assert "host\\|pipe" in md and "a\\|b" in md


# --------------------------------------------------------------- HTTP + MCP
async def test_http_v1_mutations_and_view(local_client, engine):
    engine.remember(
        tenant_id="tenant_a", scope="global", text="http glassbox wording sample",
        entity="host-http", attr="spec", val="H1", source_ref="memo_http",
    )
    async with local_client(token="tok_a") as client:
        r = await client.get("/v1/mutations?limit=10")
        assert r.status_code == 200, r.text
        payload = r.json()
        assert payload["ok"] is True and payload["count"] >= 1
        assert any(m["entity"] == "host-http" for m in payload["mutations"])
        v = await client.get("/v1/view?days=7")
        assert v.status_code == 200, v.text
        assert "text/markdown" in v.headers.get("content-type", "")
        assert "Active Structured Facts" in v.text and "host-http" in v.text


async def test_mcp_remember_recall_glassbox(live_server, mcp):
    import httpx

    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        assert (await cli.initialize()).status_code == 200
        r1 = cli.payload(await cli.tools_call("remember", {
            "text": "mcp glassbox host specification version one", "scope": "global",
            "entity": "example-arm-main", "attr": "spec", "val": "2C/12G",
            "source_ref": "memo_mcp1",
        }))
        assert r1["ok"] is True and r1["entity"] == "example-arm-main" and r1["val"] == "2C/12G"
        r2 = cli.payload(await cli.tools_call("remember", {
            "text": "mcp glassbox host specification version two", "scope": "global",
            "entity": "example-arm-main", "attr": "spec", "val": "4C/24G",
            "source_ref": "memo_mcp2",
        }))
        assert r2["ok"] is True and r2["id"] != r1["id"]
        rec = cli.payload(await cli.tools_call("recall", {
            "query": "mcp glassbox host specification",
        }))
        assert rec["ok"] is True
        assert "filtered_out" in rec
        assert rec["filtered_out"]["superseded_or_expired"] >= 1
        assert rec["hits"] and rec["hits"][0]["id"] == r2["id"]
        assert set(rec["hits"][0]["score_breakdown"]) == {
            "lex", "cos", "decay", "importance", "access_boost", "kg_boost"}


def test_v21_migration_on_old_db_shape(tmp_path):
    """Old-shape DB (pre-v2.1 columns) gains slots + mutation_log idempotently."""
    db = tmp_path / "old21.db"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE memory (rowid INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL UNIQUE, tenant_id TEXT NOT NULL, "
        "project_id TEXT NOT NULL DEFAULT '', agent_id TEXT NOT NULL DEFAULT '', "
        "scope TEXT NOT NULL DEFAULT 'agent', user_id TEXT NOT NULL DEFAULT '', "
        "text TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '', "
        "meta_json TEXT NOT NULL DEFAULT '{}', embedding BLOB, "
        "embedding_dim INTEGER NOT NULL DEFAULT 0, hash TEXT NOT NULL DEFAULT '', "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "deleted INTEGER NOT NULL DEFAULT 0, dedupe_key TEXT NOT NULL DEFAULT '', "
        "valid_from REAL, valid_until REAL, supersedes_id TEXT, "
        "importance REAL DEFAULT 0.5, access_count INTEGER DEFAULT 0, "
        "last_accessed_at REAL, ttl_days REAL, archived INTEGER DEFAULT 0)"
    )
    now = time.time()
    con.execute(
        "INSERT INTO memory(id,tenant_id,text,created_at,updated_at)"
        " VALUES(?,?,?,?,?)",
        ("legacy21", "t", "legacy slotless row wording", now, now),
    )
    con.commit()
    con.close()
    from tiermem.db import MemoryEngine

    eng = MemoryEngine(db)
    try:
        item = eng.get("legacy21", tenant_id="t")
        assert item["entity"] == "" and item["attr"] == "" and item["source_ref"] == ""
        eng.remember(tenant_id="t", scope="global", text="legacy upgraded slot row",
                     entity="host-l", attr="spec", val="L1", source_ref="memo_l")
        assert eng.list_mutations(limit=5)
    finally:
        eng.close()
