"""P1 lightweight bi-temporal knowledge graph, guardrails, context pack, lint."""
from __future__ import annotations

import sqlite3

import httpx

from tiermem.db import MemoryEngine


def test_migration_preserves_legacy_rows_and_is_idempotent(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE memory (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            tenant_id TEXT NOT NULL,
            project_id TEXT NOT NULL DEFAULT '',
            agent_id TEXT NOT NULL DEFAULT '',
            scope TEXT NOT NULL DEFAULT 'agent',
            user_id TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '',
            meta_json TEXT NOT NULL DEFAULT '{}',
            embedding BLOB,
            embedding_dim INTEGER NOT NULL DEFAULT 0,
            hash TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            deleted INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE kg_edges (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant_id TEXT NOT NULL,
            project_id TEXT NOT NULL DEFAULT '',
            src_id TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'relates',
            weight REAL NOT NULL DEFAULT 1.0,
            created_at REAL NOT NULL
        );
        INSERT INTO memory(id, tenant_id, text, created_at, updated_at)
        VALUES('m1', 't', 'legacy row', 1.0, 1.0);
        INSERT INTO kg_edges(tenant_id, project_id, src_id, dst_id, relation, weight, created_at)
        VALUES('t', '', 'm1', 'm2', 'related', 1.0, 1.0);
        """
    )
    conn.commit()
    conn.close()

    engine = MemoryEngine(db)
    try:
        tables = {
            r[0] for r in engine._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"kg_entities", "kg_edges", "guardrails"} <= tables
        cols = {r[1] for r in engine._conn.execute("PRAGMA table_info(kg_edges)")}
        assert {"src_entity", "dst_entity", "fact", "valid_from", "valid_until",
                "recorded_at", "confidence", "source_ref"} <= cols
        assert engine._conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0] == 1
        assert engine._conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0] == 1
        assert engine._conn.execute(
            "SELECT relation FROM kg_edges WHERE src_id='m1'"
        ).fetchone()[0] == "related"
    finally:
        engine.close()
    engine2 = MemoryEngine(db)
    try:
        assert engine2._conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0] == 1
    finally:
        engine2.close()


def test_note_fact_supersedes_and_impact(tmp_path):
    engine = MemoryEngine(tmp_path / "kg.db")
    try:
        first = engine.note_fact(
            tenant_id="t", src=" Service-A ", relation="depends_on", dst="DB-1",
            fact="old fact", source_ref="doc:1", confidence=0.9,
            src_kind="service", dst_kind="db",
        )
        assert first["src"] == "service-a" and first["dst"] == "db-1"
        assert first["entities"][0]["kind"] == "service"
        assert first["superseded_ids"] == []
        second = engine.note_fact(
            tenant_id="t", src="service-a", relation="depends_on", dst="db-1",
            fact="new fact", source_ref="doc:2",
        )
        assert second["superseded_ids"] == [first["edge_id"]]
        rows = engine._conn.execute(
            "SELECT fact, valid_until FROM kg_edges ORDER BY rowid"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["fact"] == "old fact" and rows[0]["valid_until"] is not None
        assert rows[1]["fact"] == "new fact" and rows[1]["valid_until"] is None
        mutations = engine.list_mutations(limit=50)
        assert any(m["action"] == "kg_supersede" for m in mutations)
        audits = engine.list_audit(tenant_id="t", limit=50)
        assert any(a["action"] == "note_fact" for a in audits)

        engine.note_fact(
            tenant_id="t", src="db-1", relation="hosted_on", dst="node-1",
            fact="db on node", source_ref="doc:3",
        )
        engine.note_fact(
            tenant_id="t", src="node-1", relation="owned_by", dst="team-1",
            fact="node owned", source_ref="doc:4",
        )
        impact1 = engine.kg_impact(tenant_id="t", entity=" Service-A ", depth=9)
        assert impact1["depth"] == 2
        assert {n["canonical_key"] for n in impact1["nodes"]} == {
            "service-a", "db-1", "node-1"
       }
        assert impact1["outbound_count"] == 1
        assert impact1["inbound_count"] == 0
        assert "doc:2" in impact1["source_refs"]
        impact2 = engine.kg_impact(tenant_id="t", entity="service-a", depth=0)
        assert impact2["depth"] == 1
        assert len(impact2["edges"]) == 1
    finally:
        engine.close()


def test_guardrails_scope_matching_and_hits(tmp_path):
    engine = MemoryEngine(tmp_path / "g.db")
    try:
        g_global = engine.add_guardrail(
            tenant_id="t", rule="never print secrets", scope="global",
            severity="hard", evidence_ref="doc:g",
        )
        g_project = engine.add_guardrail(
            tenant_id="t", rule="no writes in p1", scope="project",
            project="p1", severity="soft", evidence_ref="doc:p",
        )
        g_entity = engine.add_guardrail(
            tenant_id="t", rule="freeze service-a", scope="entity",
            entity="service-a", severity="hard",
        )
        listed = engine.list_guardrails(tenant_id="t")
        assert len(listed) == 3
        check = engine.guardrail_check(tenant_id="t", project="p1", entity="service-a")
        matched_ids = {g["id"] for g in check["guardrails"]}
        assert matched_ids == {
            g_global["guardrail"]["id"],
            g_project["guardrail"]["id"],
            g_entity["guardrail"]["id"],
        }
        assert check["matched"] == 3
        assert all(g["hit_count"] == 1 for g in check["guardrails"])
        check2 = engine.guardrail_check(tenant_id="t", project="p2", entity="other")
        assert {g["id"] for g in check2["guardrails"]} == {g_global["guardrail"]["id"]}
        stored = engine.list_guardrails(tenant_id="t")
        by_id = {g["id"]: g for g in stored}
        assert by_id[g_global["guardrail"]["id"]]["hit_count"] == 2
        assert by_id[g_global["guardrail"]["id"]]["last_hit_at"]
    finally:
        engine.close()


def test_context_pack_caps_increments_and_binding(tmp_path):
    engine = MemoryEngine(tmp_path / "c.db")
    try:
        engine.upsert_scope(scope_id="example-scope", title="Example App")
        engine.upsert_binding(
            integration="example-app", kind="project",
            external_id="/srv/example-app", scope_id="example-scope",
        )
        engine.note_fact(
            tenant_id="t", src="dispatch-core", relation="depends_on",
            dst="tiermem", fact="\nmulti line fact that should stay one line",
            source_ref="repo:README.md",
        )
        for i in range(12):
            engine.note_fact(
                tenant_id="t", src="dispatch-core", relation="relates_to",
                dst=f"node-{i}", fact="x" * 150, source_ref=f"doc:{i}",
            )
        engine.add_guardrail(
            tenant_id="t", rule="deny destructive actions " + "y" * 250,
            scope="entity", entity="dispatch-core", severity="hard",
            evidence_ref="policy:1",
        )
        mem = engine.remember(
            tenant_id="t", project_id="example-scope", agent_id="worker",
            scope="project", text="dispatch memory " * 20,
            entity="dispatch-core", attr="port", val="8765",
            source_ref="config:env", dedupe=False,
        )
        pack = engine.context_pack(
            tenant_id="t", cwd="/srv/example-app", entity="dispatch-core",
        )
        assert pack["project"] == "example-scope"
        assert pack["resolved"]["matched"] is True
        text = pack["pack_text"]
        assert len(text.splitlines()) <= 10
        assert len(text) <= 1000
        assert "Entity: dispatch-core" in text
        assert pack["guardrails"] and pack["guardrails"][0]["hit_count"] == 1
        assert pack["memories"] and pack["memories"][0]["id"] == mem["id"]
        assert pack["memories"][0]["access_count"] == 1
        details = engine.get(mem["id"], tenant_id="t")
        assert details["access_count"] == 1
        assert "repo:README.md" in pack["source_refs"]
    finally:
        engine.close()


def test_graph_and_lint(tmp_path):
    engine = MemoryEngine(tmp_path / "l.db")
    try:
        engine.note_fact(
            tenant_id="t", src="svc", relation="uses_model", dst="model-a",
            fact="uses", source_ref="doc:1",
        )
        engine._conn.execute(
            "INSERT INTO kg_entities(canonical_key, tenant_id, kind, name, status, source_ref,"
            " created_at, updated_at) VALUES('orphan-one','t','service','orphan_one',"
            "'active','', '2020-01-01T00:00:00+00:00','2020-01-01T00:00:00+00:00')"
        )
        engine._conn.execute(
            "INSERT INTO guardrails(id, tenant_id, scope, rule, severity, status,"
            " valid_from, created_at, updated_at) VALUES('stale-1','t','global',"
            "'old rule','hard','active','2020-01-01T00:00:00+00:00',"
            "'2020-01-01T00:00:00+00:00','2020-01-01T00:00:00+00:00')"
        )
        engine.remember(
            tenant_id="t", project_id="p", agent_id="a", scope="project",
            text="long prose " * 40, dedupe=False,
        )
        engine._conn.commit()
        graph = engine.graph("t")
        assert graph["stats"]["node_count"] >= 3
        assert graph["stats"]["active_edge_count"] == 1
        assert graph["guardrail_counts"]["total"] == 1
        lint = engine.lint("t")
        orphan_keys = {e["canonical_key"] for e in lint["orphan_entities"]}
        assert "orphan-one" in orphan_keys
        assert lint["long_prose_memory_count"] == 1
        assert lint["missing_source_ref_count"] >= 1
        assert lint["stale_guardrail_count"] == 1
        assert isinstance(lint["duplicate_entity_candidates"], list)
    finally:
        engine.close()


async def test_http_kg_endpoints(local_client):
    async with local_client() as client:
        note = await client.post(
            "/api/kg/note_fact",
            json={
                "src": "Web-Svc", "relation": "depends_on", "dst": "DB",
                "fact": "web depends db", "source_ref": "doc:web",
                "confidence": 0.7, "src_kind": "service", "dst_kind": "database",
            },
        )
        assert note.status_code == 200
        body = note.json()
        assert body["ok"] is True and body["src"] == "web-svc"
        impact = await client.get("/api/kg/impact/Web-Svc?depth=2")
        assert impact.status_code == 200
        assert impact.json()["depth"] == 2
        assert impact.json()["edges"]

        guard = await client.post(
            "/api/guardrails",
            json={
                "rule": "no drop", "scope": "entity", "entity": "web-svc",
                "severity": "hard", "evidence_ref": "doc:g",
            },
        )
        assert guard.status_code == 200
        gid = guard.json()["guardrail"]["id"]
        listed = await client.get("/api/guardrails", params={"entity": "web-svc"})
        assert listed.status_code == 200 and listed.json()["count"] >= 1
        check = await client.post(
            "/api/guardrails/check",
            json={"entity": "web-svc", "project": "default"},
        )
        assert check.status_code == 200 and check.json()["matched"] >= 1
        assert any(g["id"] == gid and g["hit_count"] == 1 for g in check.json()["guardrails"])

        mem = await client.post(
            "/api/memories",
            json={
                "text": "web service port is 8765", "scope": "project",
                "project": "ctxp", "agent": "weba", "entity": "web-svc",
                "attr": "port", "val": "8765", "source_ref": "doc:m",
            },
        )
        assert mem.status_code == 200
        pack = await client.get(
            "/api/context-pack", params={"project": "ctxp", "entity": "web-svc"}
        )
        assert pack.status_code == 200
        pack_data = pack.json()
        assert pack_data["ok"] is True
        assert len(pack_data["pack_text"].splitlines()) <= 10
        assert len(pack_data["pack_text"]) <= 1000
        assert len(pack_data["memories"]) >= 1
        assert pack_data["memories"][0]["access_count"] == 1

        graph = await client.get("/api/graph")
        assert graph.status_code == 200
        graph_data = graph.json()
        assert graph_data["ok"] is True
        assert any(n["canonical_key"] == "web-svc" for n in graph_data["nodes"])
        assert any(e["relation"] == "depends_on" for e in graph_data["edges"])

        lint = await client.get("/api/lint")
        assert lint.status_code == 200
        assert lint.json()["ok"] is True
        assert "orphan_entities" in lint.json()
        assert "missing_source_ref_count" in lint.json()
        lint_post = await client.post("/api/lint")
        assert lint_post.status_code == 200
        assert lint_post.json()["ok"] is True


async def test_mcp_kg_tools(live_server, mcp):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as client:
        cli = mcp(client)
        await cli.initialize()
        listing = (await cli.tools_list()).json()["result"]["tools"]
        names = {tool["name"] for tool in listing}
        assert {"note_fact", "kg_impact", "add_guardrail", "guardrail_check"} <= names
        noted = cli.payload(await cli.tools_call(
            "note_fact",
            {
                "src": "mcp-svc", "relation": "implements", "dst": "api",
                "fact": "mcp svc implements api", "source_ref": "test:mcp",
                "src_kind": "service", "dst_kind": "api",
            },
        ))
        assert noted["ok"] is True
        impact = cli.payload(await cli.tools_call(
            "kg_impact", {"entity": "mcp-svc", "depth": 1}
        ))
        assert impact["ok"] is True and impact["edges"]
        guard = cli.payload(await cli.tools_call(
            "add_guardrail",
            {"rule": "mcp guard", "scope": "entity", "entity": "mcp-svc"},
        ))
        assert guard["ok"] is True
        checked = cli.payload(await cli.tools_call(
            "guardrail_check", {"entity": "mcp-svc"}
        ))
        assert checked["ok"] is True and checked["matched"] >= 1
