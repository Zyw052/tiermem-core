"""Installation defaults and a real non-editable wheel smoke test."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

from tiermem.config import Config, default_data_dir

ROOT = Path(__file__).resolve().parent.parent


def _source_checkout(path: Path) -> Path:
    (path / "src" / "tiermem").mkdir(parents=True)
    (path / "pyproject.toml").write_text("[project]\nname='example'\n", encoding="utf-8")
    (path / "src" / "tiermem" / "__init__.py").write_text("", encoding="utf-8")
    return path


def test_source_checkout_retains_writable_repo_data(tmp_path):
    root = _source_checkout(tmp_path / "checkout")
    cfg = Config.load(root=root, env={"HOME": str(tmp_path / "home")})
    assert cfg.data_dir == root / "data"
    assert cfg.db_path == root / "data" / "tiermem.db"
    cfg.ensure_dirs()
    assert cfg.data_dir.is_dir()


def test_non_checkout_uses_xdg_user_data(tmp_path):
    root = tmp_path / "installed"
    root.mkdir()
    home = tmp_path / "home"
    xdg = tmp_path / "xdg"
    cfg = Config.load(root=root, env={"HOME": str(home), "XDG_DATA_HOME": str(xdg)})
    assert cfg.data_dir == xdg / "tiermem"
    cfg.ensure_dirs()
    assert cfg.data_dir.is_dir()
    if os.name != "nt":
        assert cfg.data_dir.stat().st_mode & 0o777 == 0o700


def test_unwritable_source_checkout_falls_back_to_user_data(tmp_path, monkeypatch):
    root = _source_checkout(tmp_path / "checkout")
    monkeypatch.setattr(os, "access", lambda *_args, **_kwargs: False)
    assert default_data_dir(root, {"HOME": str(tmp_path / "home")}) == (
        tmp_path / "home" / ".local" / "share" / "tiermem"
    )


def test_explicit_data_and_db_paths_still_win(tmp_path):
    data = tmp_path / "custom-data"
    db = tmp_path / "custom" / "memory.db"
    cfg = Config.load(
        root=tmp_path,
        env={"TIERMEM_DATA_DIR": str(data), "TIERMEM_DB_PATH": str(db)},
    )
    assert cfg.data_dir == data
    assert cfg.db_path == db


def test_non_editable_wheel_install_uses_user_data_outside_checkout():
    """Build, install and invoke a wheel in an ephemeral, isolated venv."""
    with tempfile.TemporaryDirectory(prefix="tiermem-wheel-smoke-") as raw_tmp:
        tmp = Path(raw_tmp)
        dist = tmp / "wheelhouse"
        work = tmp / "work"
        home = tmp / "home"
        xdg = tmp / "user-data"
        work.mkdir()
        home.mkdir()
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        built = subprocess.run(
            [
                sys.executable, "-m", "pip", "wheel", "--no-deps",
                "--no-build-isolation", "--wheel-dir", str(dist), str(ROOT),
            ],
            cwd=work,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert built.returncode == 0, built.stdout + built.stderr
        wheels = list(dist.glob("tiermem_core-*.whl"))
        assert len(wheels) == 1

        environment = venv.EnvBuilder(with_pip=True)
        env_dir = tmp / "venv"
        environment.create(env_dir)
        python = env_dir / "bin" / "python"
        command = env_dir / "bin" / "tiermem-seed-policies"
        if os.name == "nt":  # pragma: no cover - exercised on Windows CI
            python = env_dir / "Scripts" / "python.exe"
            command = env_dir / "Scripts" / "tiermem-seed-policies.exe"
        installed = subprocess.run(
            [str(python), "-m", "pip", "install", "--no-deps", str(wheels[0])],
            cwd=work,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert installed.returncode == 0, installed.stdout + installed.stderr

        run_env = {**clean_env, "XDG_DATA_HOME": str(xdg)}
        completed = subprocess.run(
            [str(command), "--tenant", "wheel-smoke"],
            cwd=work,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert json.loads(completed.stdout)["created_count"] == 7
        expected_db = xdg / "tiermem" / "tiermem.db"
        assert expected_db.is_file()

        inspected = subprocess.run(
            [
                str(python), "-I", "-c",
                "import json, tiermem; from pathlib import Path; "
                "print(json.dumps({'package': tiermem.__file__, "
                "'web': (Path(tiermem.__file__).parent / 'web' / 'index.html').is_file()}))",
            ],
            cwd=work,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert inspected.returncode == 0, inspected.stdout + inspected.stderr
        package = json.loads(inspected.stdout)
        assert Path(package["package"]).is_relative_to(env_dir)
        assert package["web"] is True
