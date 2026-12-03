"""FTS5/BM25, CJK segmentation, time decay and 1-hop knowledge graph."""
from __future__ import annotations

import time


def test_cjk_fts_recall(engine):
    engine.add(tenant_id="t", scope="global", text="主人喜欢埃塞俄比亚耶加雪菲手冲咖啡")
    engine.add(tenant_id="t", scope="global", text="今天天气很好适合散步")
    hits = engine.search(tenant_id="t", scope="agent", query="耶加雪菲", limit=10)
    assert hits
    assert "耶加雪菲" in hits[0]["text"]
    assert any("天气" in hit["text"] for hit in hits) is False


def test_english_bm25(engine):
    keep = engine.add(tenant_id="t", scope="global",
                      text="deploy the kubernetes cluster on friday")
    engine.add(tenant_id="t", scope="global", text="buy milk and bread")
    hits = engine.search(tenant_id="t", scope="agent", query="kubernetes", limit=10)
    assert hits and hits[0]["id"] == keep


def test_like_fallback_for_substring(engine):
    rid = engine.add(tenant_id="t", scope="global", text="feature flag rollout plan")
    hits = engine.search(tenant_id="t", scope="agent", query="rollout", limit=10)
    assert rid in {h["id"] for h in hits}


def test_time_decay_prefers_recent(engine):
    old = engine.add(tenant_id="t", scope="global", text="alpha beta gamma")
    new = engine.add(tenant_id="t", scope="global", text="alpha beta gamma")
    with engine._lock, engine._conn:
        engine._conn.execute(
            "UPDATE memory SET created_at=? WHERE id=?", (time.time() - 365 * 86400, old)
        )
    hits = engine.search(tenant_id="t", scope="agent", query="alpha", limit=10)
    assert hits[0]["id"] == new
    assert {old, new} <= {hit["id"] for hit in hits}


def test_kg_one_hop_edges(engine):
    first = engine.add(tenant_id="t", project_id="p", scope="project",
                       text="shared alpha graph memory")
    second = engine.add(tenant_id="t", project_id="p", scope="project",
                        text="shared alpha graph memory two", related_to=first)
    stats = engine.stats("t")
    assert stats["kg_edges"] == 2
    hits = engine.search(tenant_id="t", project_id="p", scope="agent",
                         query="shared alpha", limit=10)
    ids = {hit["id"] for hit in hits}
    assert {first, second} <= ids


def test_stats_reports_fts(engine):
    engine.add(tenant_id="t", scope="global", text="stats check")
    stats = engine.stats("t")
    assert stats["fts5"] is True
    assert stats["total"] == 1
    assert stats["by_scope"]["global"] == 1
