"""End-to-end MCP Streamable HTTP over a real uvicorn worker."""
from __future__ import annotations

import httpx

EXPECTED = {
    "remember", "recall", "forget", "profile", "list", "ingest_turn",
    "propose_memory", "list_candidates", "review_candidate",
    "note_fact", "kg_impact", "add_guardrail", "guardrail_check",
}


async def test_tools_list_and_full_flow(live_server, mcp):
    async with httpx.AsyncClient(base_url=live_server, timeout=15.0) as c:
        cli = mcp(c)
        init = await cli.initialize()
        assert init.status_code == 200
        assert "protocolVersion" in init.json()["result"]

        response = await cli.tools_list()
        assert response.status_code == 200
        names = {tool["name"] for tool in response.json()["result"]["tools"]}
        assert names == EXPECTED

        response = await cli.tools_call(
            "remember", {"text": "主人喜欢耶加雪菲手冲咖啡", "scope": "global"}
        )
        payload = cli.payload(response)
        assert payload["ok"] is True
        record_id = payload["id"]

        response = await cli.tools_call("recall", {"query": "耶加雪菲"})
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["count"] >= 1
        assert "耶加雪菲" in payload["hits"][0]["text"]

        response = await cli.tools_call("list", {"limit": 10})
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["total"] >= 1

        response = await cli.tools_call("profile", {})
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["version"]
        assert payload["stats"]["fts5"] is True

        response = await cli.tools_call("forget", {"record_id": record_id})
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["deleted"] == 1

        response = await cli.tools_call("recall", {"query": "耶加雪菲"})
        assert cli.payload(response)["count"] == 0


async def test_mcp_over_bearer(live_server, mcp):
    headers = {"Authorization": "Bearer tok_a"}
    async with httpx.AsyncClient(base_url=live_server, headers=headers, timeout=15.0) as c:
        cli = mcp(c, token="tok_a")
        assert (await cli.initialize()).status_code == 200
        response = await cli.tools_call(
            "remember", {"text": "remote tenant memory", "scope": "project"}
        )
        payload = cli.payload(response)
        assert payload["ok"] is True
        assert payload["tenant_id"] == "tenant_a"

        response = await cli.tools_call("list", {"limit": 5})
        payload = cli.payload(response)
        assert payload["total"] == 1
