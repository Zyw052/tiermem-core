"""Single-file backup/restore (engine VACUUM INTO + HTTP download)."""
from __future__ import annotations

from tiermem.db import MemoryEngine


def test_backup_and_restore(engine, tmp_path):
    record_id = engine.add(tenant_id="t", scope="global", text="backup this memory")
    target = tmp_path / "snapshot.db"
    engine.backup_to(target)
    assert target.is_file()
    assert target.read_bytes()[:16].startswith(b"SQLite format 3")

    restored = MemoryEngine(target)
    try:
        hits = restored.search(tenant_id="t", scope="agent", query="backup", limit=5)
        assert hits and hits[0]["id"] == record_id
    finally:
        restored.close()


async def test_api_backup_download(local_client):
    async with local_client() as c:
        created = await c.post("/api/memories",
                               json={"text": "download me please", "scope": "global"})
        assert created.status_code == 200
        response = await c.get("/api/backup")
        assert response.status_code == 200
        assert response.content[:16].startswith(b"SQLite format 3")
        disposition = response.headers.get("content-disposition", "")
        assert "attachment" in disposition
        assert ".db" in disposition
