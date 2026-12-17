"""v2: schema migration, bi-temporal superseding, absolute scoring, GC."""
from __future__ import annotations

import sqlite3
import time


def _ids(hits):
    return [h["id"] for h in hits]


# --------------------------------------------------------------- migration
def test_schema_migration_from_old_db(tmp_path):
    from tiermem.db import MemoryEngine

    db = tmp_path / "old.db"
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
        "deleted INTEGER NOT NULL DEFAULT 0, dedupe_key TEXT NOT NULL DEFAULT '')"
    )
    now = time.time()
    con.execute(
        "INSERT INTO memory(id,tenant_id,text,tags,created_at,updated_at) VALUES(?,?,?,?,?,?)",
        ("oldguard", "t", "guardrail rule text", "guardrail,rule", now - 1000, now - 1000),
    )
    con.execute(
        "INSERT INTO memory(id,tenant_id,text,tags,created_at,updated_at) VALUES(?,?,?,?,?,?)",
        ("oldplain", "t", "plain note text", "misc", now - 2000, now - 2000),
    )
    con.commit()
    con.close()

    eng = MemoryEngine(db)
    try:
        cols = {r[1] for r in eng._conn.execute("PRAGMA table_info(memory)")}
        for col in ("valid_from", "valid_until", "supersedes_id", "importance",
                    "access_count", "last_accessed_at", "ttl_days", "archived"):
            assert col in cols, col
        idx = {r[0] for r in eng._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memory'")}
        assert "idx_memory_valid" in idx
        guard = eng.get("oldguard", tenant_id="t")
        plain = eng.get("oldplain", tenant_id="t")
        assert guard["importance"] == 0.8
        assert plain["importance"] == 0.5
        assert guard["valid_from"] == now - 1000
        assert guard["archived"] == 0 and guard["access_count"] == 0
        assert guard["valid_until"] is None
        # Idempotent: reopening must not flip an explicitly-set importance.
        with eng._lock, eng._conn:
            eng._conn.execute("UPDATE memory SET importance=0.2 WHERE id='oldguard'")
    finally:
        eng.close()
    eng2 = MemoryEngine(db)
    try:
        assert eng2.get("oldguard", tenant_id="t")["importance"] == 0.2
    finally:
        eng2.close()


def test_fresh_engine_has_v2_columns(engine):
    rid = engine.remember(
        tenant_id="t", scope="global", text="fresh v2 row about quokkas",
        tags=["rule"], dedupe_key="fresh.v2",
    )["id"]
    item = engine.get(rid, tenant_id="t")
    assert item["valid_from"] is not None
    assert item["valid_until"] is None
    assert item["importance"] == 0.8  # inferred from rule tag
    assert item["access_count"] == 0 and item["archived"] == 0


# ------------------------------------------------------------ superseding
def test_global_same_dedupe_key_supersedes_across_project_agent(engine):
    first = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="phoenix host alpha specification two cores memory",
        dedupe_key="rule.host.spec",
    )
    second = engine.remember(
        tenant_id="t", project_id="p2", agent_id="a2", scope="global",
        text="phoenix host alpha specification four cores memory",
        dedupe_key="rule.host.spec",
    )
    assert first["id"] != second["id"]
    assert second.get("supersedes_id") == first["id"] or second.get("superseded_id") == first["id"]
    old = engine.get(first["id"], tenant_id="t")
    new = engine.get(second["id"], tenant_id="t")
    assert old["valid_until"] is not None
    assert new["valid_until"] is None
    assert new["supersedes_id"] == first["id"]
    # Default recall hard-filters historical rows.
    hits = engine.search(tenant_id="t", project_id="p2", agent_id="a2",
                          scope="agent", query="phoenix host alpha specification")
    assert first["id"] not in _ids(hits)
    assert second["id"] in _ids(hits)
    hist = engine.search(tenant_id="t", project_id="p2", agent_id="a2",
                          scope="agent", query="phoenix host alpha specification",
                          include_historical=True)
    assert first["id"] in _ids(hist) and second["id"] in _ids(hist)


def test_explicit_supersedes_id(engine):
    first = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="agent",
        text="first explicit target about blue widgets inventory counts",
    )
    second = engine.remember(
        tenant_id="t", project_id="p", agent_id="a", scope="agent",
        text="second explicit replacement about crimson gadgets shipment",
        supersedes_id=first["id"],
    )
    assert second["id"] != first["id"]
    assert second.get("supersedes_id") == first["id"]
    assert engine.get(first["id"], tenant_id="t")["valid_until"] is not None
    assert engine.get(second["id"], tenant_id="t")["supersedes_id"] == first["id"]


def test_global_exact_duplicate_is_noop(engine):
    first = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="exact duplicate noop wording stays single row",
        dedupe_key="rule.exact",
    )
    second = engine.remember(
        tenant_id="t", project_id="p1", agent_id="a1", scope="global",
        text="exact duplicate noop wording stays single row",
        dedupe_key="rule.exact",
    )
    assert second["id"] == first["id"]
    assert second["action"] == "updated"
    assert engine.get(first["id"], tenant_id="t")["valid_until"] is None
    assert engine.stats("t")["total"] == 1


# --------------------------------------------------------------- scoring
def test_lex_absolute_is_monotonic_no_inversion():
    from tiermem.db import lex_absolute_scale

    # FTS5 bm25: more negative = more relevant (verified on this host).
    assert lex_absolute_scale(-12.0) > lex_absolute_scale(-3.0)
    assert lex_absolute_scale(-3.0) > lex_absolute_scale(-0.5)
    assert lex_absolute_scale(-0.5) > lex_absolute_scale(0.0)
    assert 0.0 <= lex_absolute_scale(-100.0) < 1.0
    assert lex_absolute_scale(0.0) == 0.0


def test_strong_match_outranks_weak_match(engine):
    strong = engine.remember(
        tenant_id="t", scope="global",
        text="quasar nebula telescope photon calibration specimen analysis",
    )
    weak = engine.remember(
        tenant_id="t", scope="global",
        text="quasar cooking banana kitchen recipe unrelated filler words here",
    )
    hits = engine.search(
        tenant_id="t", scope="agent",
        query="quasar nebula telescope photon calibration", limit=10,
    )
    assert hits and hits[0]["id"] == strong["id"]
    scores = {h["id"]: h["score"] for h in hits}
    assert scores[strong["id"]] > scores[weak["id"]]
    assert all(0.0 <= s <= 1.0 for s in scores.values())


def test_importance_decay_floor():
    from tiermem.db import _decay_value

    now = time.time()
    old_core = _decay_value(created_at=now - 3650 * 86400, last_accessed_at=None,
                            importance=0.8, half_life_days=30.0, now=now)
    old_low = _decay_value(created_at=now - 3650 * 86400, last_accessed_at=None,
                           importance=0.1, half_life_days=30.0, now=now)
    assert old_core >= 0.5
    assert old_low < 0.01


def test_access_reinforcement_bumps_count(engine):
    rid = engine.remember(
        tenant_id="t", scope="global", text="reinforcement target about walruses",
    )["id"]
    hits = engine.search(tenant_id="t", scope="agent", query="walruses reinforcement")
    assert hits and hits[0]["id"] == rid
    assert hits[0]["access_count"] == 1
    assert hits[0]["last_accessed_at"] is not None
    hits2 = engine.search(tenant_id="t", scope="agent", query="walruses reinforcement")
    assert hits2[0]["access_count"] == 2
    assert engine.get(rid, tenant_id="t")["access_count"] == 2


# --------------------------------------------------------------------- GC
def test_gc_dry_run_then_archival_and_ttl(engine):
    now = time.time()
    ttl_row = engine.remember(
        tenant_id="t", scope="global", text="ttl expiring ephemeral zebra note",
        ttl_days=1, importance=0.9, dedupe_key="gc.ttl",
    )["id"]
    arch_row = engine.remember(
        tenant_id="t", scope="global", text="archivable stale low importance yodel note",
        importance=0.2, dedupe_key="gc.arch",
    )["id"]
    keep_row = engine.remember(
        tenant_id="t", scope="global", text="keeper recent high importance xenon note",
        importance=0.9, dedupe_key="gc.keep",
    )["id"]
    with engine._lock, engine._conn:
        engine._conn.execute(
            "UPDATE memory SET created_at=?, valid_from=? WHERE id=?",
            (now - 2 * 86400, now - 2 * 86400, ttl_row),
        )
        engine._conn.execute(
            "UPDATE memory SET created_at=?, last_accessed_at=NULL WHERE id=?",
            (now - 200 * 86400, arch_row),
        )

    dry = engine.gc(dry_run=True)
    assert dry["dry_run"] is True
    assert ttl_row in dry["expired_ttl_ids"]
    assert arch_row in dry["archived_ids"]
    # Dry run writes nothing.
    assert engine.get(ttl_row, tenant_id="t")["valid_until"] is None
    assert engine.get(arch_row, tenant_id="t")["archived"] == 0

    real = engine.gc(dry_run=False)
    assert ttl_row in real["expired_ttl_ids"]
    assert arch_row in real["archived_ids"]
    assert engine.get(ttl_row, tenant_id="t")["valid_until"] is not None
    assert engine.get(arch_row, tenant_id="t")["archived"] == 1
    # Never hard-deleted: both rows still retrievable by id.
    assert engine.get(ttl_row, tenant_id="t") is not None
    assert engine.get(arch_row, tenant_id="t") is not None
    assert engine.get(keep_row, tenant_id="t")["valid_until"] is None
    # Archived/expired rows are hidden by default, visible historically.
    hits = engine.search(tenant_id="t", scope="agent", query="zebra yodel xenon")
    hit_ids = _ids(hits)
    assert ttl_row not in hit_ids and arch_row not in hit_ids
    hist = engine.search(tenant_id="t", scope="agent", query="zebra yodel xenon",
                          include_historical=True)
    assert ttl_row in _ids(hist)


def test_gc_module_cli_dry_run(engine, tmp_path):
    from tiermem.gc import gc as gc_fn

    engine.remember(tenant_id="t", scope="global", text="gc module row about otters",
                    ttl_days=0.001)
    result = gc_fn(engine=engine, dry_run=True)
    assert result["dry_run"] is True


# ---------------------------------------------------------------- MCP/HTTP
async def test_mcp_remember_recall_v2_params(live_server, mcp):
    import httpx

    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        assert (await cli.initialize()).status_code == 200
        r1 = cli.payload(await cli.tools_call("remember", {
            "text": "mcp v2 host specification two cores", "scope": "global",
            "dedupe_key": "mcp.host.spec", "importance": 0.9,
        }))
        assert r1["ok"] is True
        r2 = cli.payload(await cli.tools_call("remember", {
            "text": "mcp v2 host specification four cores", "scope": "global",
            "dedupe_key": "mcp.host.spec",
        }))
        assert r2["ok"] is True and r2["id"] != r1["id"]
        rec = cli.payload(await cli.tools_call("recall", {
            "query": "mcp v2 host specification",
        }))
        rec_ids = [h["id"] for h in rec["hits"]]
        assert r1["id"] not in rec_ids and r2["id"] in rec_ids
        hist = cli.payload(await cli.tools_call("recall", {
            "query": "mcp v2 host specification", "include_historical": True,
        }))
        hist_ids = [h["id"] for h in hist["hits"]]
        assert r1["id"] in hist_ids
