"""Container defaults, startup guidance and single-worker safeguards."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tiermem.config import Config, validate_single_worker
from tiermem.server import create_app

ROOT = Path(__file__).resolve().parent.parent


def test_docker_defaults_to_8765_without_auth_trap():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "TIERMEM_PORT=8765" in dockerfile
    assert "EXPOSE 8765" in dockerfile
    assert "TIERMEM_ALLOW_LOCALHOST=false" not in dockerfile
    assert "TIERMEM_DB_PATH=" not in dockerfile
    assert "8421" not in dockerfile
    assert '--host \\"${TIERMEM_HOST:-0.0.0.0}\\"' in dockerfile

    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./data:/data" in compose
    assert "${TIERMEM_PORT:-8765}" in compose
    assert "${WEB_CONCURRENCY:-1}" in compose
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "TIERMEM_V3_ACL_MODE=shadow" in env_example
    assert "DOES NOT enforce ACLs" in env_example


def test_single_worker_validation_is_actionable():
    validate_single_worker(None)
    validate_single_worker("1")
    for value in (0, 2, "many"):
        with pytest.raises(ValueError, match="one HTTP worker|integer 1"):
            validate_single_worker(value)


def _cli_env(tmp_path):
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("TIERMEM_") and key != "WEB_CONCURRENCY"
    }
    env["PYTHONPATH"] = str(ROOT / "src")
    env["HOME"] = str(tmp_path / "home")
    return env


@pytest.mark.parametrize(
    "extra_env,args",
    [
        ({}, ["--workers", "2"]),
        ({"WEB_CONCURRENCY": "2"}, []),
    ],
)
def test_cli_rejects_multiple_workers_before_opening_database(tmp_path, extra_env, args):
    env = _cli_env(tmp_path)
    env.update(extra_env)
    completed = subprocess.run(
        [sys.executable, "-m", "tiermem", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 2
    assert "requires exactly one HTTP worker" in completed.stderr
    assert not list(tmp_path.rglob("*.db"))


def test_unconfigured_auth_and_shadow_emit_startup_guidance(tmp_path, caplog):
    cfg = Config.load(root=tmp_path, data_dir=tmp_path / "data", env={})
    cfg.allow_localhost = False
    with caplog.at_level(logging.WARNING, logger="tiermem.server"):
        application = create_app(cfg)
    try:
        messages = [record.getMessage() for record in caplog.records]
        assert any("TIERMEM_TOKENS" in message for message in messages)
        assert any("TIERMEM_WEB_AUTH_SECRET" in message for message in messages)
        assert any("does not enforce" in message for message in messages)
    finally:
        application.tiermem.shutdown()
