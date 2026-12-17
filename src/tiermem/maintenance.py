"""Deterministic, zero-LLM maintenance previews and skill drafts.

Previewing never changes live memory. Candidate generation is explicit and uses
only the existing review queue; no external model or network client is called.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any, Iterable

from .db import MemoryEngine

_WORD = re.compile(r"\w+", re.UNICODE)
_SPACE = re.compile(r"\s+")


def _clip(value: Any, limit: int = 240) -> str:
    return _SPACE.sub(" ", str(value or "")).strip()[:limit]


def _normalized(value: Any) -> str:
    return " ".join(_WORD.findall(str(value or "").casefold()))


def _tokens(value: Any) -> set[str]:
    return set(_normalized(value).split())


def _canonical(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(rows, key=lambda row: (
        float(row.get("updated_at") or 0.0),
        float(row.get("created_at") or 0.0), str(row["id"]),
    ))


def _finding(
    kind: str, rows: list[dict[str, Any]], reason: str,
    *, similarity: float | None = None,
) -> dict[str, Any]:
    canonical = _canonical(rows)
    others = sorted(
        (row for row in rows if row["id"] != canonical["id"]),
        key=lambda row: str(row["id"]),
    )
    ordered = [canonical, *others]
    result: dict[str, Any] = {
        "kind": kind,
        "memory_ids": [str(row["id"]) for row in ordered],
        "canonical_id": str(canonical["id"]),
        "scope": canonical["scope"],
        "project": canonical["project_id"],
        "agent": canonical["agent_id"],
        "reason": reason,
        "suggested_action": "review_only",
        "text": _clip(canonical["text"]),
    }
    if similarity is not None:
        result["similarity"] = round(float(similarity), 4)
    if kind == "conflict":
        result["entity"] = str(canonical.get("entity") or "")
        result["attr"] = str(canonical.get("attr") or "")
        result["values"] = {
            str(row["id"]): _clip(row.get("val") or row["text"])
            for row in ordered
        }
    return result


def _rows(engine: MemoryEngine, tenant_id: str, limit: int) -> list[dict[str, Any]]:
    with engine._lock:
        rows = engine._conn.execute(
            "SELECT * FROM memory WHERE tenant_id=? AND deleted=0"
            " AND COALESCE(archived,0)=0 ORDER BY updated_at DESC, id LIMIT ?",
            (tenant_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def _detect(
    rows: list[dict[str, Any]], *, now: float, stale_days: int, threshold: float,
) -> list[dict[str, Any]]:
    active = [row for row in rows if row.get("valid_until") is None]
    findings: list[dict[str, Any]] = []
    partitions: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in active:
        partitions[(row["scope"], row["project_id"], row["agent_id"])].append(row)

    for partition in partitions.values():
        exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in partition:
            normalized = _normalized(row["text"])
            if normalized:
                exact[normalized].append(row)
        for group in exact.values():
            if len(group) > 1:
                findings.append(_finding(
                    "duplicate", group,
                    "Identical normalized text occurs in multiple active rows.",
                ))

        for index, left in enumerate(partition):
            left_norm = _normalized(left["text"])
            if len(left_norm) < 12:
                continue
            left_tokens = _tokens(left["text"])
            for right in partition[index + 1:]:
                right_norm = _normalized(right["text"])
                if len(right_norm) < 12 or left_norm == right_norm:
                    continue
                length_ratio = min(len(left_norm), len(right_norm)) / max(
                    len(left_norm), len(right_norm)
                )
                if length_ratio < 0.65:
                    continue
                right_tokens = _tokens(right["text"])
                union = left_tokens | right_tokens
                jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
                sequence = SequenceMatcher(None, left_norm, right_norm).ratio()
                similarity = max(jaccard, sequence)
                if similarity >= threshold:
                    findings.append(_finding(
                        "near_duplicate", [left, right],
                        "Active rows have highly similar text and need manual review.",
                        similarity=similarity,
                    ))

    slots: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in active:
        entity = str(row.get("entity") or "").strip()
        attr = str(row.get("attr") or "").strip()
        if entity and attr:
            slots[(row["scope"], entity, attr)].append(row)
    for (scope, entity, attr), group in slots.items():
        values = {_normalized(row.get("val") or row["text"]) for row in group}
        if len(group) > 1 and len(values) > 1:
            findings.append(_finding(
                "conflict", group,
                f"Active rows disagree on {entity}.{attr} in scope {scope}.",
            ))

    superseded_ids = {
        str(row["supersedes_id"]) for row in active if row.get("supersedes_id")
    }
    for row in rows:
        updated = float(row.get("updated_at") or row.get("created_at") or 0.0)
        accessed = float(row.get("last_accessed_at") or 0.0)
        if row.get("valid_until") is None and max(updated, accessed) < now - stale_days * 86400:
            findings.append(_finding(
                "stale", [row],
                f"Active row has not been updated or accessed for over {stale_days} days.",
            ))

        reasons: list[str] = []
        valid_until = row.get("valid_until")
        if valid_until is not None and float(valid_until) <= now:
            reasons.append("valid_until has elapsed")
        ttl_days = row.get("ttl_days")
        if valid_until is None and ttl_days is not None:
            valid_from = float(row.get("valid_from") or row.get("created_at") or 0.0)
            if now - valid_from > float(ttl_days) * 86400:
                reasons.append("ttl_days has elapsed")
        if reasons and str(row["id"]) not in superseded_ids:
            findings.append(_finding(
                "expired", [row], "Expired candidate: " + " and ".join(reasons) + ".",
            ))

    order = {"duplicate": 0, "near_duplicate": 1, "conflict": 2, "expired": 3, "stale": 4}
    findings.sort(key=lambda item: (order[item["kind"]], item["memory_ids"], item["reason"]))
    return findings


def _candidate_key(tenant_id: str, finding: dict[str, Any]) -> str:
    identity = json.dumps(
        [tenant_id, finding["kind"], finding["memory_ids"]],
        ensure_ascii=False, separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return f"maintenance.{finding['kind']}.{digest}"


def _existing_keys(engine: MemoryEngine, tenant_id: str) -> set[str]:
    with engine._lock:
        rows = engine._conn.execute(
            "SELECT proposal_json FROM memory_candidates"
            " WHERE tenant_id=? AND family='maintenance_review'", (tenant_id,),
        ).fetchall()
    keys: set[str] = set()
    for row in rows:
        try:
            proposal = json.loads(row["proposal_json"] or "{}")
        except (ValueError, TypeError):
            continue
        key = str(proposal.get("dedupe_key") or "")
        if key:
            keys.add(key)
    return keys


def consolidate_preview(
    engine: MemoryEngine, *, tenant_id: str,
    generate_candidates: bool = False, stale_days: int = 90,
    near_duplicate_threshold: float = 0.88, row_limit: int = 500,
    finding_limit: int = 100, actor: str = "system", now: float | None = None,
) -> dict[str, Any]:
    """Inspect memory with local rules; optionally enqueue idempotent reviews."""
    stale_days = int(stale_days)
    if not 1 <= stale_days <= 3650:
        raise ValueError("stale_days must be between 1 and 3650")
    threshold = float(near_duplicate_threshold)
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be between 0.5 and 1.0")
    row_limit = max(1, min(int(row_limit), 2000))
    finding_limit = max(1, min(int(finding_limit), 500))
    current = float(time.time() if now is None else now)
    rows = _rows(engine, str(tenant_id), row_limit)
    findings = _detect(
        rows, now=current, stale_days=stale_days, threshold=threshold,
    )
    selected = findings[:finding_limit]
    generation = {
        "requested": bool(generate_candidates), "created": 0,
        "skipped_existing": 0, "candidate_ids": [],
    }
    if generate_candidates:
        # The reentrant engine lock keeps the check-and-propose sequence atomic
        # within this process and preserves existing candidates after review.
        with engine._lock:
            existing = _existing_keys(engine, str(tenant_id))
            for finding in selected:
                key = _candidate_key(str(tenant_id), finding)
                if key in existing:
                    generation["skipped_existing"] += 1
                    continue
                outcome = engine.propose_memory(
                    tenant_id=str(tenant_id),
                    text=f"Review {finding['kind']}: {finding['reason']}",
                    scope=finding["scope"], project_id=finding["project"],
                    agent_id=finding["agent"],
                    tags=["p15", "consolidation", finding["kind"]],
                    meta={"finding": finding, "zero_llm": True}, dedupe_key=key,
                    evidence_refs=[
                        {"source_type": "memory", "source_id": record_id}
                        for record_id in finding["memory_ids"]
                    ],
                    reason=finding["reason"], created_by=str(actor or "system"),
                    target_ref=finding["canonical_id"], family="maintenance_review",
                )
                existing.add(key)
                generation["created"] += 1
                generation["candidate_ids"].append(outcome["candidate"]["candidate_id"])
    return {
        "ok": True, "tenant_id": str(tenant_id), "rule_engine": "zero-llm-v1",
        "generated_at": current, "memory_rows_examined": len(rows),
        "finding_count": len(findings),
        "counts": dict(sorted(Counter(item["kind"] for item in findings).items())),
        "findings": selected, "candidate_generation": generation,
        "live_memory_modified": False,
    }


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = re.split(r"[,\s]+", value) if isinstance(value, str) else value
    if not isinstance(items, Iterable):
        return []
    return list(dict.fromkeys(str(item).strip() for item in items if str(item).strip()))


def render_skill_draft(
    engine: MemoryEngine, *, tenant_id: str, memory_ids: Any = None,
    tags: Any = None, title: str = "Operational Experience", limit: int = 50,
) -> str:
    """Render selected active memories as Markdown without writing any files."""
    ids = _string_list(memory_ids)
    selected_tags = set(_string_list(tags))
    if not ids and not selected_tags:
        raise ValueError("memory_ids or tags are required")
    rows = _rows(engine, str(tenant_id), 2000)
    by_id = {str(row["id"]): row for row in rows if row.get("valid_until") is None}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record_id in ids:
        row = by_id.get(record_id)
        if row is not None:
            selected.append(row)
            seen.add(record_id)
    if selected_tags:
        for row in rows:
            record_id = str(row["id"])
            row_tags = set(_string_list(row.get("tags") or ""))
            if (
                record_id not in seen and row.get("valid_until") is None
                and selected_tags & row_tags
            ):
                selected.append(row)
                seen.add(record_id)
    selected = selected[:max(1, min(int(limit), 100))]
    if not selected:
        raise ValueError("no active memories matched the selection")

    def section(row: dict[str, Any]) -> str:
        row_tags = set(_string_list(row.get("tags") or ""))
        if row_tags & {"guardrail", "safety", "rule", "policy"}:
            return "Guardrails"
        if row_tags & {"architecture", "decision", "preference"}:
            return "Decision rules"
        return "Procedure"

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[section(row)].append(row)
    safe_title = _clip(title, 80) or "Operational Experience"
    all_tags = sorted({tag for row in selected for tag in _string_list(row.get("tags"))})
    lines = [
        f"# Skill: {safe_title}", "",
        "> Manual deterministic draft. Review before use; no content was sent to an LLM.", "",
        "## When to use", "",
        "Use this draft when the task matches: " + ", ".join(f"`{tag}`" for tag in all_tags) + ".", "",
    ]
    for name in ("Procedure", "Decision rules", "Guardrails"):
        if name not in grouped:
            continue
        lines.extend([f"## {name}", ""])
        for index, row in enumerate(grouped[name], 1):
            prefix = f"{index}." if name == "Procedure" else "-"
            lines.append(f"{prefix} {_clip(row['text'], 1200)}")
        lines.append("")
    lines.extend([
        "## Verification checklist", "",
        "- [ ] Confirm each step against current evidence.",
        "- [ ] Remove secrets and environment-only details before sharing.",
        "- [ ] Test the procedure in an isolated environment first.", "",
        "## Sources", "",
    ])
    for row in selected:
        source = _clip(row.get("source_ref") or f"memory:{row['id']}", 300).replace("`", "'")
        lines.append(f"- `{row['id']}` (revision {int(row.get('revision') or 1)}): `{source}`")
    lines.append("")
    return "\n".join(lines)
