"""Static guards: standalone package has no AstrBot or heavy-module coupling."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def test_no_astrbot_references():
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text("utf-8")
        if "astrbot" in text.lower():
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"AstrBot coupling found: {offenders}"


def test_removed_heavy_modules_absent():
    names = {"summarizer.py", "evaluator.py", "migrator.py", "retriever.py",
             "host_providers.py", "_conf_schema.json", "metadata.yaml"}
    present = {p.name for p in (ROOT).rglob("*") if p.is_file() and ".git" not in p.parts}
    assert names.isdisjoint(present)


def test_no_external_vector_db_dependency():
    pyproject = (ROOT / "pyproject.toml").read_text("utf-8").lower()
    for heavy in ("faiss", "chroma", "milvus", "qdrant", "pgvector", "weaviate", "numpy"):
        assert heavy not in pyproject


def test_package_imports():
    import tiermem
    from tiermem.db import MemoryEngine
    from tiermem.server import create_app

    assert tiermem.__version__
    assert MemoryEngine and create_app
