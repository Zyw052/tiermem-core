"""Scope matrix: global/project/agent visibility and tenant isolation."""
from __future__ import annotations


def _ids(hits):
    return {hit["id"] for hit in hits}


def test_scope_matrix(engine):
    tenant = "t1"
    g = engine.add(tenant_id=tenant, project_id="p1", agent_id="a1",
                   scope="global", text="shared fact global")
    p = engine.add(tenant_id=tenant, project_id="p1", agent_id="a1",
                   scope="project", text="shared fact project")
    a = engine.add(tenant_id=tenant, project_id="p1", agent_id="a1",
                   scope="agent", text="shared fact agent")

    same_agent = engine.search(tenant_id=tenant, project_id="p1", agent_id="a1",
                               scope="agent", query="shared fact", limit=20)
    assert {g, p, a} <= _ids(same_agent)

    other_agent = engine.search(tenant_id=tenant, project_id="p1", agent_id="a2",
                                scope="agent", query="shared fact", limit=20)
    other_ids = _ids(other_agent)
    assert g in other_ids and p in other_ids
    assert a not in other_ids

    other_project = engine.search(tenant_id=tenant, project_id="p2", agent_id="a9",
                                  scope="agent", query="shared fact", limit=20)
    op_ids = _ids(other_project)
    assert g in op_ids
    assert p not in op_ids and a not in op_ids

    other_tenant = engine.search(tenant_id="t2", project_id="p1", agent_id="a1",
                                 scope="agent", query="shared fact", limit=20)
    assert other_tenant == []


def test_global_scope_query_only_global(engine):
    g = engine.add(tenant_id="t", project_id="p", agent_id="a",
                   scope="global", text="alpha global")
    engine.add(tenant_id="t", project_id="p", agent_id="a",
               scope="project", text="alpha project")
    hits = engine.search(tenant_id="t", project_id="p", agent_id="a",
                         scope="global", query="alpha", limit=20)
    assert _ids(hits) == {g}


async def test_tenant_isolation_over_http(local_client, remote_client):
    async with remote_client(token="tok_a") as c:
        created = await c.post(
            "/api/memories",
            json={"text": "tenant a secret", "scope": "global"},
        )
        assert created.status_code == 200
        assert created.json()["ok"] is True

    async with remote_client(token="tok_a") as c:
        data = (await c.get("/api/memories", params={"query": "secret"})).json()
        assert data["total"] == 1

    async with remote_client(token="tok_b") as c:
        data = (await c.get("/api/memories", params={"query": "secret"})).json()
        assert data["total"] == 0
        assert data["items"] == []


def test_invalid_scope_rejected(engine):
    import pytest

    with pytest.raises(ValueError):
        engine.add(tenant_id="t", text="x", scope="world")
    with pytest.raises(ValueError):
        engine.search(tenant_id="t", scope="world", query="x")
