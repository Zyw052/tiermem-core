"""Controlled archival GC for tiermem-core.

Callable as ``python -m tiermem.gc [--dry-run] [--db-path PATH]``.
Never hard-deletes rows; see :meth:`tiermem.db.MemoryEngine.gc`.
v2.1: real (non-dry-run) expire/archive mutations are appended to the
append-only ``mutation_log`` by the engine (actions ``expire``/``archive``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import Config
from .db import MemoryEngine


def gc(db_path: str | Path | None = None, *, dry_run: bool = False,
       engine: MemoryEngine | None = None) -> dict[str, Any]:
    """Run GC against ``engine`` or a database at ``db_path`` (config default)."""
    if engine is not None:
        return engine.gc(dry_run=dry_run)
    if db_path is None:
        db_path = Config.load().db_path
    eng = MemoryEngine(db_path)
    try:
        return eng.gc(dry_run=dry_run)
    finally:
        eng.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="tiermem controlled GC (never hard-deletes)")
    parser.add_argument("--dry-run", action="store_true", help="report candidates without writing")
    parser.add_argument("--db-path", default=None, help="override configured DB path")
    args = parser.parse_args()
    result = gc(db_path=args.db_path, dry_run=bool(args.dry_run))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
