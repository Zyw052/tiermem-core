"""Relay hardening coverage: tenant isolation, CSRF, secrets, WAL stress, scripts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from tiermem.config import Config
from tiermem.db import MemoryEngine
from tiermem.server import create_app

ROOT = Path(__file__).resolve().parent.parent


async def test_graph_and_lint_are_tenant_isolated(remote_client, engine):
    engine.note_fact(
        tenant_id="tenant_a", src="alpha-node", relation="uses", dst="alpha-dep",
        fact="alpha node uses alpha dep", source_ref="ref:a",
    )
    engine.note_fact(
        tenant_id="tenant_b", src="beta-node", relation="uses", dst="beta-dep",
        fact="beta node uses beta dep", source_ref="ref:b",
    )
    with engine._lock:
        engine._conn.execute(
            "INSERT INTO kg_entities(canonical_key, tenant_id, kind, name, status)"
            " VALUES('beta-orphan','tenant_b','service','beta_orphan','active')"
        )
        engine._conn.commit()

    async with remote_client(token="tok_a") as client:
        graph = (await client.get("/api/graph")).json()
        keys_a = {node["canonical_key"] for node in graph["nodes"]}
        assert {"alpha-node", "alpha-dep"} <= keys_a
        assert "beta-node" not in keys_a and "beta-orphan" not in keys_a
        lint_a = (await client.get("/api/lint")).json()
        assert "beta-orphan" not in {
            entity["canonical_key"] for entity in lint_a["orphan_entities"]
        }

    async with remote_client(token="tok_b") as client:
        graph_b = (await client.get("/api/graph")).json()
        keys_b = {node["canonical_key"] for node in graph_b["nodes"]}
        assert "beta-node" in keys_b and "beta-orphan" in keys_b
        assert "alpha-node" not in keys_b and "alpha-dep" not in keys_b
        lint_b = (await client.get("/api/lint")).json()
        assert "beta-orphan" in {
            entity["canonical_key"] for entity in lint_b["orphan_entities"]
        }
        assert "alpha-node" not in {
            entity["canonical_key"] for entity in lint_b["orphan_entities"]
        }


async def test_gc_is_scoped_to_caller_tenant(local_client, engine):
    older = time.time() - 10 * 86400
    expired_a = engine.remember(
        tenant_id="tenant_a", scope="global", text="expired tenant a record",
        ttl_days=1, dedupe=False,
    )
    expired_b = engine.remember(
        tenant_id="tenant_b", scope="global", text="expired tenant b record",
        ttl_days=1, dedupe=False,
    )
    with engine._lock, engine._conn:
        engine._conn.execute(
            "UPDATE memory SET created_at=?, valid_from=? WHERE tenant_id IN (?,?)",
            (older, older, "tenant_a", "tenant_b"),
        )

    async with local_client() as client:
        response = await client.post(
            "/api/gc",
            json={"dry_run": False},
            headers={"X-Tiermem-Tenant": "tenant_a"},
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["tenant_id"] == "tenant_a"
    assert expired_a["id"] in payload["expired_ids"]
    assert expired_b["id"] not in payload["expired_ids"]
    assert engine.get(expired_a["id"], tenant_id="tenant_a")["valid_until"] is not None
    assert engine.get(expired_b["id"], tenant_id="tenant_b")["valid_until"] is None


async def test_remote_management_writes_require_admin_but_reads_still_work(
    remote_client, engine
):
    async with remote_client(token="tok_a") as client:
        assert (await client.get("/v1/mutations")).status_code == 200
        assert (await client.get("/v1/view")).status_code == 200
        assert (await client.get("/api/backup")).status_code == 403
        assert (await client.post(
            "/api/config", json={"half_life_days": 10}
        )).status_code == 403
        assert (await client.post(
            "/api/gc", json={"dry_run": True}
        )).status_code == 403

    engine.upsert_loadout(agent_id="a1", role="admin", read_only=False)
    async with remote_client(token="tok_a") as client:
        assert (await client.post(
            "/api/config", json={"half_life_days": 10}
        )).status_code == 200
        assert (await client.post(
            "/api/gc", json={"dry_run": True}
        )).status_code == 200


async def test_web_session_csrf_origin_and_host_guards(
    app, config, remote_client, local_client
):
    config.web_auth_username = "admin"
    config.web_auth_password = "correct-horse-battery"
    config.web_auth_secret = "test-signing-secret-0123456789abcdef"
    async with remote_client() as client:
        login = await client.post(
            "/api/web-auth/login",
            json={"username": "admin", "password": "correct-horse-battery"},
        )
        assert login.status_code == 200, login.text

        cross_origin = await client.post(
            "/api/memories",
            content="text=cross-origin&scope=global",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Origin": "https://evil.example",
            },
        )
        assert cross_origin.status_code == 403
        assert cross_origin.json()["error"] == "csrf_rejected"

        simple_form = await client.post(
            "/api/config",
            content="half_life_days=5",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert simple_form.status_code == 403

        cross_site = await client.post(
            "/api/config",
            json={"half_life_days": 5},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status_code == 403

        same_origin = await client.post(
            "/api/memories",
            json={"text": "same origin browser write", "scope": "global"},
            headers={"Origin": "https://testserver"},
        )
        assert same_origin.status_code == 200, same_origin.text

        with_header = await client.post(
            "/api/memories",
            json={"text": "requested-with browser write", "scope": "global"},
            headers={"X-Tiermem-Requested-With": "XMLHttpRequest"},
        )
        assert with_header.status_code == 200, with_header.text

    async with local_client() as client:
        bad_host = await client.get("/api/status", headers={"Host": "evil.example"})
        assert bad_host.status_code == 421
        assert bad_host.json()["error"] == "invalid_host"


async def test_health_status_and_ui_surface_acl_shadow_warning(local_client):
    async with local_client() as client:
        health = (await client.get("/healthz")).json()
        assert health["acl"] == {
            "mode": "shadow", "enforced": False, "shadow": True,
        }
        assert any(
            "does not enforce" in notice for notice in health["security_notices"]
        )
        status = (await client.get("/api/status")).json()
        assert status["config"]["v3_acl_mode"] == "shadow"
        assert status["config"]["acl_enforced"] is False
        assert any(
            "does not enforce" in notice
            for notice in status["config"]["security_notices"]
        )
        html = (await client.get("/")).text
        app_js = (await client.get("/app.js")).text
        i18n_js = (await client.get("/i18n.js")).text
        assert "./app.js" in html
        assert "v3_acl_mode" in app_js
        assert "security_notices" in app_js
        assert "安全提示" in i18n_js


def test_settings_env_precedence_masking_and_posix_mode(tmp_path):
    env = {
        "HOME": str(tmp_path / "home"),
        "TIERMEM_EMBED_BASE_URL": "https://embed.example.com/v1",
        "TIERMEM_EMBED_API_KEY": "placeholder-env-embedding-key-123",
        "TIERMEM_HALF_LIFE_DAYS": "9",
        "TIERMEM_DEFAULT_SCOPE": "project",
    }
    config = Config.load(root=ROOT, data_dir=tmp_path / "data", env=env)
    config.save_runtime({
        "embed_api_key": "placeholder-attempt-override",
        "half_life_days": 99,
        "default_scope": "global",
        "embed_model": "custom/model",
    })
    assert config.embed_api_key == "placeholder-env-embedding-key-123"
    assert config.half_life_days == 9.0
    assert config.default_scope == "project"
    assert config.embed_model == "custom/model"
    saved = json.loads(config.settings_path.read_text(encoding="utf-8"))
    assert "embed_api_key" not in saved
    assert "half_life_days" not in saved
    assert "default_scope" not in saved
    assert saved["embed_model"] == "custom/model"
    if os.name != "nt":
        assert os.stat(config.settings_path).st_mode & 0o777 == 0o600
    public_text = json.dumps(config.public())
    assert "placeholder-env-embedding-key-123" not in public_text
    assert config.public()["embedding"]["api_key_masked"] == "********"
    assert "TIERMEM_EMBED_API_KEY" in config.public()["env_overrides"]


async def test_config_http_never_echoes_plaintext_keys(tmp_path):
    config = Config.load(
        root=ROOT,
        data_dir=tmp_path / "data",
        env={
            "HOME": str(tmp_path / "home"),
            "TIERMEM_EMBED_BASE_URL": "https://embed.example.com/v1",
            "TIERMEM_EMBED_API_KEY": "placeholder-http-env-key-abc123",
        },
    )
    application = create_app(config)
    try:
        transport = httpx.ASGITransport(app=application, client=("127.0.0.1", 51234))
        async with httpx.AsyncClient(
            transport=transport, base_url="https://localhost", timeout=15.0
        ) as client:
            got = await client.get("/api/config")
            assert got.status_code == 200
            assert "placeholder-http-env-key-abc123" not in got.text
            assert got.json()["config"]["embedding"]["api_key_masked"] == "********"
            updated = await client.post(
                "/api/config",
                json={"embedding": {
                    "base_url": "https://embed.example.com/v1",
                    "api_key": "placeholder-attacker-overwrite",
                }},
            )
            assert updated.status_code == 200, updated.text
            assert "placeholder-http-env-key-abc123" not in updated.text
            assert "placeholder-attacker-overwrite" not in updated.text
            assert config.embed_api_key == "placeholder-http-env-key-abc123"
    finally:
        application.tiermem.shutdown()


def test_multithreaded_sqlite_wal_contention_stress(tmp_path):
    db_path = tmp_path / "stress.db"
    seed = MemoryEngine(db_path)
    seed.close()

    engines = [MemoryEngine(db_path) for _ in range(4)]
    barrier = threading.Barrier(len(engines))
    errors: list[str] = []

    def worker(index: int, engine: MemoryEngine) -> None:
        tenant = f"tx{index}"
        try:
            barrier.wait(timeout=10)
            for n in range(12):
                outcome = engine.remember(
                    tenant_id=tenant, project_id="p", agent_id=f"a{index}",
                    scope="project", text=f"worker {index} stress record {n} wal contention",
                    dedupe=False, source_ref=f"ref:{index}:{n}",
                )
                hits = engine.search(
                    tenant_id=tenant, project_id="p", agent_id=f"a{index}",
                    scope="project", query="wal contention", limit=50,
                )
                if not any(hit["id"] == outcome["id"] for hit in hits):
                    errors.append(f"missing search hit {index}:{n}")
                items, total = engine.list_memories(
                    tenant_id=tenant, project_id="p", agent_id=f"a{index}",
                    scope="project", limit=50,
                )
                if total < 1 or not items:
                    errors.append(f"empty list {index}:{n}")
            engine.note_fact(
                tenant_id=tenant, src=f"svc-{index}", relation="uses",
                dst=f"db-{index}", fact=f"svc {index} uses db {index}",
                source_ref=f"ref:{index}",
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{index}: {type(exc).__name__}: {exc}")

    threads = [
        threading.Thread(target=worker, args=(index, engine), daemon=True)
        for index, engine in enumerate(engines)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    try:
        assert not any(thread.is_alive() for thread in threads)
        assert errors == []
        checker = MemoryEngine(db_path)
        try:
            with checker._lock:
                total = checker._conn.execute(
                    "SELECT COUNT(1) FROM memory"
                ).fetchone()[0]
                integrity = checker._conn.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]
            assert total == 48
            assert integrity == "ok"
            for index in range(4):
                graph = checker.graph(f"tx{index}")
                assert graph["stats"]["active_edge_count"] == 1
        finally:
            checker.close()
    finally:
        for engine in engines:
            engine.close()


def _clean_script_env() -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("TIERMEM_")
        and key not in {"PROJECTS_JSON", "WEB_CONCURRENCY"}
    }
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


def test_scripts_accept_board_path_and_fail_cleanly(tmp_path):
    env = _clean_script_env()
    for script in ("scripts/seed_topology.py", "scripts/mem_lint.py"):
        helped = subprocess.run(
            [sys.executable, str(ROOT / script), "--help"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20,
            check=False,
        )
        assert helped.returncode == 0, helped.stdout + helped.stderr
        assert "--board-path" in helped.stdout

    missing_seed = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "seed_topology.py"),
            "--db-path", str(tmp_path / "missing.db"),
        ],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20,
        check=False,
    )
    assert missing_seed.returncode == 2
    assert "--board-path" in missing_seed.stderr
    assert "Traceback" not in missing_seed.stderr
    assert not (tmp_path / "missing.db").exists()

    missing_lint = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "mem_lint.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20,
        check=False,
    )
    assert missing_lint.returncode == 2
    assert "--board-path" in missing_lint.stderr
    assert "Traceback" not in missing_lint.stderr


def test_seed_topology_runs_from_generic_board_without_private_path(tmp_path):
    env = _clean_script_env()
    board = tmp_path / "projects.json"
    board.write_text(
        json.dumps({
            "projects": {
                "demo-service": {
                    "status": "active",
                    "repo": str(tmp_path),
                    "title": "Demo Service",
                    "current_state": "running generic example",
                    "host": "demo.example.com",
                    "kb_memo_id": "memo-demo-1",
                }
            }
        }),
        encoding="utf-8",
    )
    db_path = tmp_path / "seeded.db"
    command = [
        sys.executable, str(ROOT / "scripts" / "seed_topology.py"),
        "--board-path", str(board),
        "--db-path", str(db_path),
        "--topology-file", str(tmp_path / "absent-topology.json"),
    ]
    first = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    payload = json.loads(first.stdout)
    assert payload["ok"] is True
    assert payload["changes"]["scopes_created"] == 1
    assert payload["changes"]["bindings_created"] == 1
    assert db_path.is_file()

    second = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    again = json.loads(second.stdout)["changes"]
    assert again["scopes_created"] == 0
    assert again["bindings_created"] == 0
