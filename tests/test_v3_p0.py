"""v3 P0: provenance, candidate review queue, audit log and feature flag."""
from __future__ import annotations

import sqlite3

import httpx

from tiermem.db import MemoryEngine


def _schema_snapshot(engine: MemoryEngine) -> tuple[set[str], set[str]]:
    with engine._lock:
        cols = {r[1] for r in engine._conn.execute("PRAGMA table_info(memory)")}
        tables = {
            r[0]
            for r in engine._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    return cols, tables


# ------------------------------------------------------------------ migration
def test_fresh_migration_idempotent(tmp_path):
    db = tmp_path / "fresh.db"
    eng = MemoryEngine(db)
    try:
        cols, tables = _schema_snapshot(eng)
        assert {"revision", "evidence_refs"} <= cols
        assert {"memory_evidence", "memory_candidates", "audit_log"} <= tables
        idx = {
            r[0]
            for r in eng._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        for expected in (
            "idx_memory_evidence_memory",
            "idx_memory_evidence_source",
            "idx_memory_candidates_status",
            "idx_memory_candidates_scope",
            "idx_memory_candidates_created",
            "idx_audit_log_tenant_ts",
            "idx_audit_log_action",
        ):
            assert expected in idx
    finally:
        eng.close()

    again = MemoryEngine(db)
    try:
        cols2, tables2 = _schema_snapshot(again)
        assert cols2 == cols
        assert tables2 == tables
    finally:
        again.close()


def test_upgrade_migration_preserves_existing_rows(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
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
        """
    )
    conn.execute(
        "INSERT INTO memory(id, tenant_id, text, created_at, updated_at)"
        " VALUES(?,?,?,?,?)",
        ("legacy-1", "default", "legacy row survives upgrade", 100.0, 100.0),
    )
    conn.commit()
    conn.close()

    eng = MemoryEngine(db)
    try:
        cols, tables = _schema_snapshot(eng)
        assert {"revision", "evidence_refs"} <= cols
        assert {"memory_evidence", "memory_candidates", "audit_log"} <= tables
        with eng._lock:
            row = eng._conn.execute(
                "SELECT id, text, revision, evidence_refs FROM memory"
            ).fetchone()
        assert row["id"] == "legacy-1"
        assert row["text"] == "legacy row survives upgrade"
        assert int(row["revision"]) == 1
        assert row["evidence_refs"] == "[]"
        item = eng.get("legacy-1", tenant_id="default")
        assert item["text"] == "legacy row survives upgrade"
        assert item["revision"] == 1
        assert item["evidence_refs"] == []
    finally:
        eng.close()

    reopened = MemoryEngine(db)
    try:
        with reopened._lock:
            count = reopened._conn.execute(
                "SELECT COUNT(1) FROM memory WHERE id='legacy-1'"
            ).fetchone()[0]
            cols_after = {
                r[1] for r in reopened._conn.execute("PRAGMA table_info(memory)")
            }
        assert int(count) == 1
        assert {"revision", "evidence_refs"} <= cols_after
    finally:
        reopened.close()


# ------------------------------------------------------------------- propose
def test_propose_is_isolated_from_live_memories(engine):
    before_total = engine.list_memories(tenant_id="t", scope="global")[1]
    outcome = engine.propose_memory(
        tenant_id="t",
        text="candidate is invisible until approved",
        scope="global",
        project_id="p1",
        agent_id="a1",
        tags="decision,draft",
        evidence_refs=[
            {"source_type": "turn", "source_id": "turn-9", "digest": "d9"}
        ],
        reason="draft from subagent",
        created_by="subagent",
    )
    cand = outcome["candidate"]
    assert cand["status"] == "pending"
    assert cand["version"] == 1
    assert cand["text"] == "candidate is invisible until approved"
    assert cand["evidence_refs"][0]["source_id"] == "turn-9"

    assert engine.list_memories(tenant_id="t", scope="global")[1] == before_total
    assert engine.search(
        tenant_id="t", scope="global", query="candidate invisible"
    ) == []
    assert engine.get(cand["candidate_id"], tenant_id="t") is None

    audit = engine.list_audit(tenant_id="t", action="propose_memory")
    assert len(audit) == 1
    assert audit[0]["target"] == cand["candidate_id"]
    assert audit[0]["actor"] == "subagent"


def test_list_candidates_filters(engine):
    c1 = engine.propose_memory(
        tenant_id="t", text="alpha candidate", scope="global",
        project_id="p1", agent_id="a1",
    )["candidate"]["candidate_id"]
    c2 = engine.propose_memory(
        tenant_id="t", text="beta candidate", scope="project",
        project_id="p2", agent_id="a2",
    )["candidate"]["candidate_id"]
    c3 = engine.propose_memory(
        tenant_id="t", text="gamma candidate", scope="agent",
        project_id="p2", agent_id="a3",
    )["candidate"]["candidate_id"]
    engine.review_candidate(
        tenant_id="t", candidate_id=c3, decision="reject", reason="dup",
        reviewer="cto",
    )

    pending, total = engine.list_candidates(tenant_id="t", status="pending")
    assert total == 2
    assert {c["candidate_id"] for c in pending} == {c1, c2}

    rejected, rtotal = engine.list_candidates(tenant_id="t", status="rejected")
    assert rtotal == 1 and rejected[0]["candidate_id"] == c3

    all_items, all_total = engine.list_candidates(tenant_id="t", status="all")
    assert all_total == 3 and len(all_items) == 3

    by_scope, _ = engine.list_candidates(tenant_id="t", status="all", scope="project")
    assert [c["candidate_id"] for c in by_scope] == [c2]

    by_project, _ = engine.list_candidates(tenant_id="t", status="all", project_id="p2")
    assert {c["candidate_id"] for c in by_project} == {c2, c3}

    by_agent, _ = engine.list_candidates(tenant_id="t", status="all", agent_id="a1")
    assert [c["candidate_id"] for c in by_agent] == [c1]

    limited, total_limited = engine.list_candidates(tenant_id="t", status="all", limit=1)
    assert len(limited) == 1 and total_limited == 3

    # tenant isolation
    other, other_total = engine.list_candidates(tenant_id="other", status="all")
    assert other_total == 0 and other == []


# --------------------------------------------------------------- review MCP
async def test_review_approve_promotes_with_evidence_revision_audit(
    live_server, mcp, engine
):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        await cli.initialize()

        response = await cli.tools_call(
            "propose_memory",
            {
                "text": "approved fact about lunar tides",
                "scope": "global",
                "tags": "fact,verified",
                "evidence_refs": [
                    {
                        "source_type": "turn",
                        "source_id": "turn-42",
                        "source_revision": "r2",
                        "quote_or_locator": "line 7",
                        "digest": "digest-42",
                    }
                ],
                "reason": "submitted by worker",
            },
        )
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["status"] == "pending"
        candidate_id = payload["candidate_id"]

        # not in live memory before approval
        response = await cli.tools_call("recall", {"query": "lunar tides"})
        assert cli.payload(response)["count"] == 0
        response = await cli.tools_call("list", {"limit": 20})
        assert cli.payload(response)["total"] == 0

        response = await cli.tools_call("list_candidates", {"status": "pending"})
        listing = cli.payload(response)
        assert listing["ok"] is True
        assert any(
            c["candidate_id"] == candidate_id for c in listing["candidates"]
        )

        # pending candidate still hidden
        response = await cli.tools_call("recall", {"query": "lunar tides"})
        assert cli.payload(response)["count"] == 0

        # wrong expected_version is a conflict and leaves candidate pending
        response = await cli.tools_call(
            "review_candidate",
            {
                "candidate_id": candidate_id,
                "decision": "approve",
                "expected_version": 2,
                "reason": "version check",
            },
        )
        conflict = cli.payload(response)
        assert conflict["ok"] is False
        assert "conflict" in conflict["error"]

        response = await cli.tools_call(
            "review_candidate",
            {
                "candidate_id": candidate_id,
                "decision": "approve",
                "expected_version": 1,
                "reason": "verified by CTO",
            },
        )
        approved = cli.payload(response)
        assert approved["ok"] is True
        assert approved["decision"] == "approved"
        assert approved["revision"] == 1
        memory_id = approved["memory_id"]
        assert approved["candidate"]["status"] == "approved"
        assert approved["candidate"]["decided_by"]

        item = engine.get(memory_id, tenant_id="default")
        assert item is not None
        assert item["text"] == "approved fact about lunar tides"
        assert item["revision"] == 1
        assert item["evidence_refs"][0]["source_id"] == "turn-42"
        assert item["tags"] == ["fact", "verified"]

        evidence = engine.list_evidence(memory_id=memory_id)
        assert len(evidence) == 1
        assert evidence[0]["memory_revision"] == 1
        assert evidence[0]["source_type"] == "turn"
        assert evidence[0]["source_id"] == "turn-42"
        assert evidence[0]["source_revision"] == "r2"
        assert evidence[0]["digest"] == "digest-42"

        response = await cli.tools_call("recall", {"query": "lunar tides"})
        hits = cli.payload(response)
        assert hits["count"] == 1
        assert hits["hits"][0]["id"] == memory_id
        assert hits["hits"][0]["revision"] == 1
        assert hits["hits"][0]["evidence_refs"][0]["source_id"] == "turn-42"

        audit = engine.list_audit(tenant_id="default")
        actions = {entry["action"] for entry in audit}
        assert "propose_memory" in actions
        assert "approve_candidate" in actions
        approve_entry = next(
            e for e in audit if e["action"] == "approve_candidate"
        )
        assert approve_entry["target"] == candidate_id
        assert approve_entry["detail"]["memory_id"] == memory_id

        # second review is rejected as non-pending
        response = await cli.tools_call(
            "review_candidate",
            {"candidate_id": candidate_id, "decision": "approve"},
        )
        assert cli.payload(response)["ok"] is False


async def test_review_reject_does_not_promote(live_server, mcp, engine):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        await cli.initialize()
        response = await cli.tools_call(
            "propose_memory",
            {
                "text": "rejected candidate should stay out of memory",
                "scope": "global",
                "evidence_refs": ["turn-77"],
            },
        )
        candidate_id = cli.payload(response)["candidate_id"]

        response = await cli.tools_call(
            "review_candidate",
            {
                "candidate_id": candidate_id,
                "decision": "reject",
                "reason": "duplicate of existing memory",
            },
        )
        rejected = cli.payload(response)
        assert rejected["ok"] is True
        assert rejected["decision"] == "rejected"
        assert rejected["memory_id"] is None
        assert rejected["candidate"]["status"] == "rejected"
        assert rejected["candidate"]["decision_reason"] == "duplicate of existing memory"

        response = await cli.tools_call("recall", {"query": "rejected candidate"})
        assert cli.payload(response)["count"] == 0
        response = await cli.tools_call("list", {"limit": 20})
        assert cli.payload(response)["total"] == 0

        audit = engine.list_audit(action="reject_candidate")
        assert len(audit) == 1
        assert audit[0]["target"] == candidate_id
        assert audit[0]["detail"]["reason"] == "duplicate of existing memory"


# ------------------------------------------------------------ feature flag
async def test_v3_feature_flag_disabled_blocks_new_tools(live_server, app, mcp):
    app.tiermem.config.v3_review_queue = False
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        await cli.initialize()
        response = await cli.tools_call(
            "propose_memory", {"text": "should be blocked"}
        )
        payload = cli.payload(response)
        assert payload["ok"] is False
        assert "disabled" in payload["error"]

        response = await cli.tools_call("list_candidates", {})
        assert cli.payload(response)["ok"] is False

        response = await cli.tools_call(
            "review_candidate",
            {"candidate_id": "missing", "decision": "approve"},
        )
        assert cli.payload(response)["ok"] is False

        response = await c.post("/api/candidates", json={"text": "blocked"})
        assert response.status_code == 503

        # legacy tools still operate normally
        response = await cli.tools_call(
            "remember", {"text": "legacy path still active", "scope": "global"}
        )
        assert cli.payload(response)["ok"] is True
        response = await cli.tools_call("recall", {"query": "legacy path"})
        assert cli.payload(response)["count"] == 1


# ---------------------------------------------------------- legacy + audit
def test_remember_revision_increment_and_audit(engine):
    first = engine.remember(
        tenant_id="t", scope="global", text="revisioned fact v1",
        dedupe_key="rev.fact", actor="tester",
        evidence_refs=[{"source_id": "src-1", "source_type": "file"}],
    )
    assert first["action"] == "inserted"
    assert first["revision"] == 1
    item = engine.get(first["id"], tenant_id="t")
    assert item["revision"] == 1
    assert item["evidence_refs"][0]["source_id"] == "src-1"
    assert len(engine.list_evidence(memory_id=first["id"])) == 1

    second = engine.remember(
        tenant_id="t", scope="global", text="revisioned fact v1",
        dedupe_key="rev.fact", actor="tester", tags="updated",
        evidence_refs=[{"source_id": "src-2", "source_type": "file"}],
    )
    assert second["id"] == first["id"]
    assert second["action"] == "updated"
    assert second["revision"] == 2
    item2 = engine.get(first["id"], tenant_id="t")
    assert item2["text"] == "revisioned fact v1"
    assert item2["revision"] == 2
    assert item2["tags"] == ["updated"]
    assert item2["evidence_refs"][0]["source_id"] == "src-2"
    evidence = engine.list_evidence(memory_id=first["id"])
    assert [(e["memory_revision"], e["source_id"]) for e in evidence] == [
        (1, "src-1"),
        (2, "src-2"),
    ]

    actions = [e["action"] for e in engine.list_audit(tenant_id="t")]
    assert "remember_insert" in actions
    assert "remember_update" in actions


async def test_legacy_mcp_tools_regression(live_server, mcp, engine):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        await cli.initialize()
        response = await cli.tools_call(
            "remember",
            {"text": "legacy regression memory", "scope": "global", "dedupe_key": "legacy.reg"},
        )
        created = cli.payload(response)
        assert created["ok"] is True and created["action"] == "inserted"
        record_id = created["id"]
        assert created["revision"] == 1

        response = await cli.tools_call(
            "remember",
            {
                "text": "legacy regression memory",
                "scope": "global",
                "dedupe_key": "legacy.reg",
                "tags": "v2",
            },
        )
        updated = cli.payload(response)
        assert updated["ok"] is True and updated["action"] == "updated"
        assert updated["revision"] == 2

        response = await cli.tools_call("recall", {"query": "legacy regression"})
        recalled = cli.payload(response)
        assert recalled["ok"] is True and recalled["count"] >= 1

        response = await cli.tools_call("list", {"limit": 10})
        listing = cli.payload(response)
        assert listing["ok"] is True and listing["total"] >= 1

        response = await cli.tools_call("profile", {})
        profile = cli.payload(response)
        assert profile["ok"] is True and profile["version"]

        response = await cli.tools_call(
            "ingest_turn", {"text": "legacy buffered turn", "role": "user"}
        )
        turn = cli.payload(response)
        assert turn["ok"] is True and turn["buffered_id"]

        response = await cli.tools_call("forget", {"record_id": record_id})
        forgotten = cli.payload(response)
        assert forgotten["ok"] is True and forgotten["deleted"] == 1

        actions = [e["action"] for e in engine.list_audit(tenant_id="default")]
        assert "remember_insert" in actions
        assert "remember_update" in actions
        assert "ingest_turn" in actions
        assert "forget" in actions


async def test_candidate_http_routes(local_client, mcp, engine):
    async with local_client() as c:
        created = await c.post(
            "/api/candidates",
            json={
                "text": "http candidate fact",
                "scope": "project",
                "project": "proj-http",
                "agent": "agent-http",
                "evidence_refs": [{"source_id": "turn-http"}],
            },
        )
        assert created.status_code == 200
        body = created.json()
        assert body["ok"] is True
        candidate_id = body["candidate_id"]

        listing = await c.get(
            "/api/candidates",
            params={"status": "pending", "project": "proj-http", "agent": "agent-http"},
        )
        assert listing.status_code == 200
        assert listing.json()["total"] == 1

        reviewed = await c.post(
            f"/api/candidates/{candidate_id}/review",
            json={"decision": "approve", "reason": "ok via http"},
        )
        assert reviewed.status_code == 200
        reviewed_body = reviewed.json()
        assert reviewed_body["ok"] is True
        memory_id = reviewed_body["memory_id"]

        recall = await c.get(
            "/api/memories",
            params={"query": "http candidate", "project": "proj-http", "agent": "agent-http"},
        )
        assert recall.status_code == 200
        assert recall.json()["total"] == 1
        assert recall.json()["items"][0]["id"] == memory_id

        audit = await c.get("/v1/audit", params={"limit": 20})
        assert audit.status_code == 200
        actions = {e["action"] for e in audit.json()["entries"]}
        assert {"propose_memory", "approve_candidate"} <= actions
