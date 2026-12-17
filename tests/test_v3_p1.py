"""v3 P1: additive migration, SQL ACL, loadouts and progressive recall."""
from __future__ import annotations

import sqlite3

import httpx

from tiermem.db import MemoryEngine


P1_COLUMNS = {"visibility", "owner_agent", "team_id", "acl_allowlist_json", "layer"}
P1_TABLES = {"scopes", "scope_bindings", "agent_loadouts"}


def _memory(engine: MemoryEngine, text: str, **kwargs) -> str:
    acl = {
        key: kwargs.pop(key)
        for key in list(kwargs)
        if key in {"visibility", "owner_agent", "team_id", "acl_allowlist", "layer"}
    }
    record_id = engine.remember(
        tenant_id=kwargs.pop("tenant_id", "t"),
        project_id=kwargs.pop("project_id", "p"),
        agent_id=kwargs.pop("agent_id", "reader"),
        scope=kwargs.pop("scope", "global"),
        text=text,
        **kwargs,
    )["id"]
    if acl:
        updated = engine.update_memory_acl(
            record_id, tenant_id="t", actor="test", **acl
        )
        assert updated is not None
    return record_id


def test_fresh_and_repeated_migration_is_idempotent(tmp_path):
    db = tmp_path / "fresh-p1.db"
    eng = MemoryEngine(db)
    rid = _memory(eng, "migration row remains intact")
    try:
        with eng._lock:
            first_schema = eng._conn.execute("PRAGMA table_info(memory)").fetchall()
            columns = {row[1] for row in first_schema}
            tables = {
                row[0]
                for row in eng._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            defaults = {row[1]: row[4] for row in first_schema}
        assert P1_COLUMNS <= columns
        assert P1_TABLES <= tables
        assert defaults["visibility"] == "'team'"
        assert defaults["owner_agent"] == "''"
        assert defaults["team_id"] == "''"
        assert defaults["acl_allowlist_json"] == "'[]'"
        assert defaults["layer"] == "'L1'"
    finally:
        eng.close()

    for _ in range(2):
        again = MemoryEngine(db)
        try:
            with again._lock:
                assert again._conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
                assert again._conn.execute("SELECT COUNT(1) FROM memory").fetchone()[0] == 1
                assert again._conn.execute("PRAGMA table_info(memory)").fetchall() == first_schema
            item = again.get(rid, tenant_id="t")
            assert item["visibility"] == "team"
            assert item["owner_agent"] == ""
            assert item["team_id"] == ""
            assert item["acl_allowlist"] == []
            assert item["layer"] == "L1"
        finally:
            again.close()


def test_upgrade_migration_preserves_legacy_rows(tmp_path):
    db = tmp_path / "legacy-p1.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE memory (rowid INTEGER PRIMARY KEY AUTOINCREMENT,"
        " id TEXT NOT NULL UNIQUE, tenant_id TEXT NOT NULL,"
        " project_id TEXT NOT NULL DEFAULT '', agent_id TEXT NOT NULL DEFAULT '',"
        " scope TEXT NOT NULL DEFAULT 'agent', user_id TEXT NOT NULL DEFAULT '',"
        " text TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '',"
        " meta_json TEXT NOT NULL DEFAULT '{}', embedding BLOB,"
        " embedding_dim INTEGER NOT NULL DEFAULT 0, hash TEXT NOT NULL DEFAULT '',"
        " created_at REAL NOT NULL, updated_at REAL NOT NULL,"
        " deleted INTEGER NOT NULL DEFAULT 0)"
    )
    con.execute(
        "INSERT INTO memory(id,tenant_id,scope,text,created_at,updated_at)"
        " VALUES('legacy','t','global','legacy live row',1.0,1.0)"
    )
    con.commit()
    con.close()

    eng = MemoryEngine(db)
    try:
        with eng._lock:
            columns = {row[1] for row in eng._conn.execute("PRAGMA table_info(memory)")}
            tables = {
                row[0]
                for row in eng._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        assert P1_COLUMNS <= columns and P1_TABLES <= tables
        item = eng.get("legacy", tenant_id="t")
        assert item["text"] == "legacy live row"
        assert item["visibility"] == "team" and item["layer"] == "L1"
    finally:
        eng.close()

    reopened = MemoryEngine(db)
    try:
        assert reopened.get("legacy", tenant_id="t")["text"] == "legacy live row"
        with reopened._lock:
            assert reopened._conn.execute("SELECT COUNT(1) FROM memory").fetchone()[0] == 1
    finally:
        reopened.close()


def test_enforce_filters_before_ranking_and_list_has_zero_leakage(tmp_path):
    eng = MemoryEngine(tmp_path / "enforce.db", acl_mode="enforce")
    try:
        eng.upsert_loadout(
            agent_id="reader", scopes=["global", "project", "agent"],
            max_layer="L2", read_only=False,
        )
        visible = {
            _memory(eng, "common global team"),
            _memory(eng, "common project team", scope="project"),
            _memory(eng, "common own private", visibility="private", owner_agent="reader"),
            _memory(
                eng, "common allowed restricted", visibility="restricted",
                acl_allowlist=["reader"],
            ),
            _memory(eng, "common blue team", team_id="blue"),
        }
        other_private = _memory(
            eng, "common other private", visibility="private", owner_agent="other"
        )
        hidden = {
            other_private,
            _memory(
                eng, "common denied restricted", visibility="restricted",
                acl_allowlist=["other"],
            ),
            _memory(eng, "common red team", team_id="red"),
            _memory(eng, "common deep layer", layer="L3"),
        }
        detailed = eng.search_detailed(
            tenant_id="t", project_id="p", agent_id="reader",
            acl_agent_id="reader", team_id="blue", scope="agent",
            query="common", limit=100,
        )
        hit_ids = {hit["id"] for hit in detailed["hits"]}
        assert visible <= hit_ids
        assert hidden.isdisjoint(hit_ids)
        assert detailed["filtered_out"]["acl"] >= len(hidden)

        listed, _ = eng.list_memories(
            tenant_id="t", project_id="p", agent_id="reader",
            acl_agent_id="reader", team_id="blue", scope="agent",
            query="common", limit=100,
        )
        listed_ids = {item["id"] for item in listed}
        assert visible <= listed_ids and hidden.isdisjoint(listed_ids)

        eng.upsert_loadout(agent_id="narrow", scopes=["global"], read_only=False)
        narrow = eng.search(
            tenant_id="t", project_id="p", agent_id="narrow",
            acl_agent_id="narrow", scope="agent", query="common", limit=100,
        )
        narrow_ids = {hit["id"] for hit in narrow}
        assert all(eng.get(rid, tenant_id="t")["scope"] == "global" for rid in narrow_ids)

        # More than limit*8 unauthorized lexical candidates must not crowd the
        # sole authorized row out of the candidate pool before Python scoring.
        for index in range(20):
            _memory(
                eng, f"ranking forbidden {index}", visibility="restricted",
                acl_allowlist=["other"],
            )
        allowed_rank = _memory(eng, "ranking authorized survivor")
        ranked = eng.search(
            tenant_id="t", project_id="p", agent_id="reader",
            acl_agent_id="reader", team_id="blue", scope="agent",
            query="ranking", limit=6,
        )
        assert {hit["id"] for hit in ranked} == {allowed_rank}
        assert eng.delete(
            tenant_id="t", record_id=other_private,
            acl_agent_id="reader", team_id="blue",
        ) == 0
        assert eng.get(other_private, tenant_id="t") is not None
    finally:
        eng.close()


def test_unknown_agent_is_least_privilege(tmp_path):
    eng = MemoryEngine(tmp_path / "unknown.db", acl_mode="enforce")
    try:
        visible = _memory(eng, "unknown safe global")
        hidden = {
            _memory(eng, "unknown private", visibility="private", owner_agent="ghost"),
            _memory(
                eng, "unknown restricted", visibility="restricted",
                acl_allowlist=["ghost"],
            ),
            _memory(eng, "unknown layer two", layer="L2"),
            _memory(eng, "unknown project scope", scope="project"),
        }
        result = eng.search_detailed(
            tenant_id="t", project_id="p", agent_id="ghost",
            acl_agent_id="ghost", scope="agent", query="unknown", limit=20,
        )
        assert {hit["id"] for hit in result["hits"]} == {visible}
        assert hidden.isdisjoint({hit["id"] for hit in result["hits"]})
        assert result["acl"]["known_agent"] is False
        assert result["acl"]["read_only"] is True
        assert eng.agent_can_write("ghost") is False
        assert eng.agent_can_propose("ghost") is False
    finally:
        eng.close()


def test_shadow_preserves_results_and_records_audit(tmp_path):
    eng = MemoryEngine(tmp_path / "shadow.db", acl_mode="off")
    try:
        public = _memory(eng, "shadow visible fact")
        private = _memory(
            eng, "shadow private fact", visibility="private", owner_agent="someone"
        )
        baseline = eng.search_detailed(
            tenant_id="t", project_id="p", agent_id="reader", scope="agent",
            query="shadow", limit=10,
        )
        assert {hit["id"] for hit in baseline["hits"]} == {public, private}
        eng.acl_mode = "shadow"
        shadow = eng.search_detailed(
            tenant_id="t", project_id="p", agent_id="reader", scope="agent",
            query="shadow", limit=10,
        )
        assert {hit["id"] for hit in shadow["hits"]} == {public, private}
        assert shadow["acl"]["would_filter"] >= 1
        assert shadow["filtered_out"]["shadow_acl"] >= 1
        entries = eng.list_audit(tenant_id="t", action="acl_shadow_recall")
        assert entries and entries[0]["detail"]["would_filter"] >= 1
        assert entries[0]["detail"]["returned"] == 2
    finally:
        eng.close()


def test_progressive_recall_budget_truncates_with_metadata(tmp_path):
    eng = MemoryEngine(tmp_path / "budget.db", acl_mode="shadow")
    try:
        eng.upsert_loadout(
            agent_id="reader", scopes=["global"], max_items=3,
            max_chars=30, read_only=False,
        )
        for index in range(5):
            _memory(eng, f"budget item {index}")
        result = eng.search_detailed(
            tenant_id="t", agent_id="reader", acl_agent_id="reader",
            scope="global", query="budget", limit=5, max_items=4, max_chars=100,
        )
        assert len(result["hits"]) == 2
        assert result["budget"]["max_items"] == 3
        assert result["budget"]["max_chars"] == 30
        assert result["budget"]["used_chars"] <= 30
        assert result["budget"]["item_source"] == "loadout"
        assert result["budget"]["char_source"] == "loadout"
        assert result["filtered_out"]["budget_items"] == 2
        assert result["filtered_out"]["budget_chars"] == 1

        requested = eng.search_detailed(
            tenant_id="t", agent_id="reader", acl_agent_id="reader",
            scope="global", query="budget", limit=5, max_items=2, max_chars=14,
        )
        assert len(requested["hits"]) == 1
        assert requested["budget"]["max_items"] == 2
        assert requested["budget"]["max_chars"] == 14
        assert requested["budget"]["item_source"] == "request"
        assert requested["budget"]["char_source"] == "request"
    finally:
        eng.close()


async def test_scope_binding_loadout_routes(local_client):
    async with local_client() as client:
        created = await client.post(
            "/api/scopes",
            json={"scope_id": "project", "title": "Project", "context_refs": ["doc:1"]},
        )
        assert created.status_code == 200
        assert created.json()["scope"]["version"] == 1
        binding = await client.post(
            "/api/bindings",
            json={
                "integration": "test", "kind": "channel", "external_id": "one",
                "scope_id": "project",
            },
        )
        assert binding.status_code == 200
        binding_id = binding.json()["binding"]["id"]
        loadout = await client.post(
            "/api/loadouts",
            json={"agent_id": "reader", "scopes": ["project"], "read_only": False},
        )
        assert loadout.status_code == 200
        assert loadout.json()["loadout"]["max_layer"] == "L2"

        assert (await client.get("/api/scopes")).json()["count"] == 1
        assert (await client.get("/api/bindings")).json()["count"] == 1
        assert (await client.get("/api/loadouts")).json()["count"] == 1
        updated = await client.put(
            "/api/scopes/project", json={"summary": "updated", "expected_version": 1}
        )
        assert updated.status_code == 200 and updated.json()["scope"]["version"] == 2
        conflict = await client.put(
            "/api/scopes/project", json={"summary": "stale", "expected_version": 1}
        )
        assert conflict.status_code == 409
        updated_loadout = await client.put(
            "/api/loadouts/reader", json={"max_items": 5, "expected_version": 1}
        )
        assert updated_loadout.status_code == 200
        assert updated_loadout.json()["loadout"]["max_items"] == 5
        assert (await client.delete(f"/api/bindings/{binding_id}")).status_code == 200
        assert (await client.delete("/api/loadouts/reader")).status_code == 200
        assert (await client.delete("/api/scopes/project")).status_code == 200


async def test_enforce_sensitive_http_routes_fail_closed(
    remote_client, local_client, engine, app
):
    engine.acl_mode = "enforce"
    app.tiermem.config.v3_acl_mode = "enforce"
    engine.upsert_loadout(
        agent_id="a1", role="reader", scopes=["global"], read_only=False
    )
    async with remote_client(token="tok_a") as client:
        for path in (
            "/api/backup", "/v1/mutations", "/v1/view", "/v1/audit",
            "/api/candidates", "/api/scopes",
        ):
            response = await client.get(path)
            assert response.status_code == 403, path
        for path, body in (
            ("/api/gc", {"dry_run": True}),
            ("/api/config", {"half_life_days": 10}),
            ("/api/buffer/consolidate", {}),
        ):
            response = await client.post(path, json=body)
            assert response.status_code == 403, path
    async with local_client() as client:
        assert (await client.get("/api/scopes")).status_code == 200
        assert (await client.get("/v1/mutations")).status_code == 200


async def test_nine_tool_contract_regression(live_server, mcp):
    expected = {
        "remember", "recall", "forget", "profile", "list", "ingest_turn",
        "propose_memory", "list_candidates", "review_candidate",
        "note_fact", "kg_impact", "add_guardrail", "guardrail_check",
    }
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as client:
        cli = mcp(client)
        await cli.initialize()
        listing = (await cli.tools_list()).json()["result"]["tools"]
        assert {tool["name"] for tool in listing} == expected
        recall_tool = next(tool for tool in listing if tool["name"] == "recall")
        assert set(recall_tool["inputSchema"]["properties"]) == {
            "query", "scope", "project", "agent", "limit", "user_id",
            "include_historical",
        }

        created = cli.payload(await cli.tools_call(
            "remember", {"text": "p1 nine tool regression", "scope": "global"}
        ))
        assert created["ok"] is True
        recalled = cli.payload(await cli.tools_call("recall", {"query": "nine tool"}))
        assert recalled["ok"] is True and recalled["count"] == 1
        assert {"ok", "count", "tenant_id", "embedding", "hits", "filtered_out"} <= set(recalled)
        assert cli.payload(await cli.tools_call("list", {}))["total"] == 1
        assert cli.payload(await cli.tools_call("profile", {}))["ok"] is True
        assert cli.payload(await cli.tools_call("ingest_turn", {"text": "one turn"}))["ok"] is True
        proposed = cli.payload(await cli.tools_call(
            "propose_memory", {"text": "candidate regression"}
        ))
        assert proposed["ok"] is True
        candidates = cli.payload(await cli.tools_call("list_candidates", {}))
        assert candidates["count"] == 1
        rejected = cli.payload(await cli.tools_call(
            "review_candidate",
            {"candidate_id": proposed["candidate_id"], "decision": "reject"},
        ))
        assert rejected["ok"] is True and rejected["decision"] == "rejected"
        forgotten = cli.payload(await cli.tools_call("forget", {"record_id": created["id"]}))
        assert forgotten["ok"] is True and forgotten["deleted"] == 1
