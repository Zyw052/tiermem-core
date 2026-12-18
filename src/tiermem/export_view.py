"""Human-readable Glass-Box diff & fact view (v2.1).

Runnable as::

    python -m tiermem.export_view --since-days 7 [--db-path PATH] [--tenant T]

Renders concise Markdown with:
  (a) Active Structured Facts table (entity | attr | val | imp | source_ref)
  (b) Recent N-day mutation_log Diff (action | ts | entity.attr | old->new | source_ref)
  (c) Orphan-source (missing source_ref) summary count

Read-only: never writes to the database (the engine is opened normally,
which may apply the idempotent v2.1 schema migration).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .db import MemoryEngine


def _cell(value: Any, limit: int = 120) -> str:
    text = str(value if value is not None else "")
    text = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _fmt_ts(ts: float) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (ValueError, OverflowError, OSError):
        return str(ts)


def render_view_markdown(
    engine: MemoryEngine, *, tenant_id: str | None = None, since_days: int = 7,
    mutation_limit: int = 200,
) -> str:
    """Render the Glass-Box Markdown view for ``tenant_id`` (all if None)."""
    days = max(0, int(since_days or 0))
    now = time.time()
    since_ts = now - days * 86400.0 if days > 0 else 0.0
    facts = engine.active_structured_facts(tenant_id, limit=500)
    mutations = engine.list_mutations(
        limit=mutation_limit, since_ts=since_ts if days > 0 else None,
        tenant_id=tenant_id,
    )
    orphan = engine.orphan_source_count(tenant_id)

    lines: list[str] = []
    title_tenant = tenant_id or "all-tenants"
    lines.append(f"# TierMem Glass-Box View (`{title_tenant}`)")
    lines.append("")
    lines.append(f"- Generated: {_fmt_ts(now)}")
    lines.append(f"- Window: last {days} day(s) (mutations since {_fmt_ts(since_ts) if days > 0 else 'epoch'})")
    lines.append(f"- Active structured facts: {len(facts)}")
    lines.append(f"- Mutations in window: {len(mutations)}")
    lines.append(f"- Orphan-source active rows (missing source_ref): {orphan}")
    lines.append("")
    lines.append("## Active Structured Facts")
    lines.append("")
    if facts:
        lines.append("| entity | attr | val | imp | source_ref |")
        lines.append("|---|---|---|---|---|")
        for f in facts:
            lines.append(
                "| {entity} | {attr} | {val} | {imp} | {src} |".format(
                    entity=_cell(f.get("entity", "")),
                    attr=_cell(f.get("attr", "")),
                    val=_cell(f.get("val", "") or f.get("text", "")),
                    imp=_cell(f"{float(f.get('importance', 0.5)):.2f}", 16),
                    src=_cell(f.get("source_ref", "")),
                )
            )
    else:
        lines.append("_No active structured facts (entity/attr slots) found._")
    lines.append("")
    lines.append(f"## Recent {days}-Day Mutation Diff")
    lines.append("")
    if mutations:
        lines.append("| action | ts | entity.attr | old->new | source_ref |")
        lines.append("|---|---|---|---|---|")
        for m in mutations:
            slot = f"{m.get('entity') or ''}.{m.get('attr') or ''}".strip(".")
            old = _cell(m.get("old_val") or "", 60)
            new = _cell(m.get("new_val") or "", 60)
            lines.append(
                "| {action} | {ts} | {slot} | {old} -> {new} | {src} |".format(
                    action=_cell(m.get("action", ""), 24),
                    ts=_cell(_fmt_ts(float(m.get("ts") or 0)), 32),
                    slot=_cell(slot, 60),
                    old=old, new=new,
                    src=_cell(m.get("source_ref", "")),
                )
            )
    else:
        lines.append("_No mutations in window._")
    lines.append("")
    lines.append("## Orphan-Source Summary")
    lines.append("")
    lines.append(f"- Orphan-source (missing source_ref) active rows: **{orphan}**")
    lines.append("- Definition: active rows with empty `source_ref` (new writes tag `meta.orphan_source=true`).")
    lines.append("")
    return "\n".join(lines)


def resolve_db_path(explicit: str | None = None) -> Path:
    """Resolve the DB path from an explicit argument or runtime configuration.

    ``Config.load`` applies ``TIERMEM_DB_PATH`` / ``TIERMEM_DATA_DIR`` and the
    portable project-local default; no installation-specific path is embedded.
    """
    if explicit:
        return Path(explicit).expanduser()
    return Path(Config.load().db_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="TierMem Glass-Box Markdown view (read-only)")
    parser.add_argument("--since-days", type=int, default=7, help="mutation window in days (default 7)")
    parser.add_argument("--db-path", default=None, help="override configured DB path")
    parser.add_argument("--tenant", default=None, help="tenant id (default: configured default tenant)")
    args = parser.parse_args()
    db_path = resolve_db_path(args.db_path)
    tenant = args.tenant or Config.load().default_tenant
    engine = MemoryEngine(db_path)
    try:
        print(render_view_markdown(engine, tenant_id=tenant, since_days=int(args.since_days)))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
