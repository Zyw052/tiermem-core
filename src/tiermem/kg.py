"""P1 knowledge graph, bi-temporal facts, guardrails, context packs and lint.

Implemented as a mixin for tiermem.db.MemoryEngine; it relies on the engine's
connection, lock and logging helpers.
"""
from __future__ import annotations

import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


def _utc_iso(ts: float | None = None) -> str:
    value = float(ts if ts is not None else time.time())
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(timespec="seconds")


def _norm_key(value: Any) -> str:
    return str(value or "").strip().lower()


def _clamp_confidence(value: Any, default: float = 0.8) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        num = float(default)
    return max(0.0, min(1.0, num))


def _unique_nonempty(values: Iterable[Any], limit: int = 50) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= limit:
            break
    return out


class KnowledgeMixin:
    def _init_kg_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS kg_entities ("
            "canonical_key TEXT PRIMARY KEY, "
            "tenant_id TEXT NOT NULL DEFAULT '', "
            "kind TEXT DEFAULT 'unknown', "
            "name TEXT, "
            "summary TEXT DEFAULT '', "
            "status TEXT DEFAULT 'active', "
            "source_ref TEXT DEFAULT '', "
            "created_at TEXT, "
            "updated_at TEXT, "
            "last_accessed_at TEXT, "
            "access_count INTEGER DEFAULT 0)"
        )
        entity_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(kg_entities)").fetchall()
        }
        if "tenant_id" not in entity_cols:
            conn.execute(
                "ALTER TABLE kg_entities ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''"
            )
        kg_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(kg_edges)").fetchall()
        }
        edge_columns = [
            ("src_entity", "ALTER TABLE kg_edges ADD COLUMN src_entity TEXT NOT NULL DEFAULT ''"),
            ("dst_entity", "ALTER TABLE kg_edges ADD COLUMN dst_entity TEXT NOT NULL DEFAULT ''"),
            ("fact", "ALTER TABLE kg_edges ADD COLUMN fact TEXT NOT NULL DEFAULT ''"),
            ("valid_from", "ALTER TABLE kg_edges ADD COLUMN valid_from TEXT"),
            ("valid_until", "ALTER TABLE kg_edges ADD COLUMN valid_until TEXT"),
            ("recorded_at", "ALTER TABLE kg_edges ADD COLUMN recorded_at TEXT"),
            ("confidence", "ALTER TABLE kg_edges ADD COLUMN confidence REAL DEFAULT 0.8"),
            ("source_ref", "ALTER TABLE kg_edges ADD COLUMN source_ref TEXT NOT NULL DEFAULT ''"),
        ]
        for column, ddl in edge_columns:
            if column not in kg_cols:
                conn.execute(ddl)
                kg_cols.add(column)
        conn.execute(
            "UPDATE kg_entities SET tenant_id=COALESCE(("
            "SELECT e.tenant_id FROM kg_edges e WHERE ("
            "e.src_entity=kg_entities.canonical_key OR e.dst_entity=kg_entities.canonical_key"
            ") AND e.tenant_id<>'' ORDER BY e.rowid DESC LIMIT 1), '') "
            "WHERE COALESCE(tenant_id,'')=''"
        )
        edge_tenants = conn.execute(
            "SELECT DISTINCT tenant_id FROM kg_edges WHERE tenant_id<>''"
        ).fetchall()
        if len(edge_tenants) == 1:
            conn.execute(
                "UPDATE kg_entities SET tenant_id=? WHERE COALESCE(tenant_id,'')=''",
                (str(edge_tenants[0]["tenant_id"]),),
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_entities_tenant "
            "ON kg_entities(tenant_id, status, canonical_key)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edges_src_active "
            "ON kg_edges(src_entity, valid_until)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edges_dst_active "
            "ON kg_edges(dst_entity, valid_until)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_edges_relation_active "
            "ON kg_edges(relation, valid_until)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS guardrails ("
            "id TEXT PRIMARY KEY, "
            "tenant_id TEXT NOT NULL DEFAULT '', "
            "scope TEXT DEFAULT 'global', "
            "project TEXT DEFAULT '', "
            "entity TEXT DEFAULT '', "
            "rule TEXT NOT NULL, "
            "severity TEXT DEFAULT 'hard', "
            "evidence_ref TEXT DEFAULT '', "
            "status TEXT DEFAULT 'active', "
            "valid_from TEXT, "
            "valid_until TEXT, "
            "hit_count INTEGER DEFAULT 0, "
            "last_hit_at TEXT, "
            "created_at TEXT, "
            "updated_at TEXT)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_guardrails_active "
            "ON guardrails(tenant_id, status, valid_until)"
        )

    @staticmethod
    def _entity_to_dict(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            return {}
        return {
            "canonical_key": row["canonical_key"],
            "kind": row["kind"] or "unknown",
            "name": row["name"] if row["name"] is not None else "",
            "summary": row["summary"] or "",
            "status": row["status"] or "active",
            "source_ref": row["source_ref"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_accessed_at": row["last_accessed_at"],
            "access_count": int(row["access_count"] or 0),
        }

    @staticmethod
    def _kg_edge_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        return {
            "id": int(row["rowid"]),
            "rowid": int(row["rowid"]),
            "tenant_id": row["tenant_id"] or "",
            "project_id": row["project_id"] or "",
            "src_entity": row["src_entity"] or "",
            "dst_entity": row["dst_entity"] or "",
            "src": row["src_entity"] or row["src_id"] or "",
            "dst": row["dst_entity"] or row["dst_id"] or "",
            "src_id": row["src_id"] or "",
            "dst_id": row["dst_id"] or "",
            "relation": row["relation"] or "relates_to",
            "fact": row["fact"] or "",
            "valid_from": row["valid_from"] if "valid_from" in keys else None,
            "valid_until": row["valid_until"] if "valid_until" in keys else None,
            "recorded_at": row["recorded_at"] if "recorded_at" in keys else None,
            "confidence": (
                float(row["confidence"])
                if "confidence" in keys and row["confidence"] is not None
                else 0.8
            ),
            "source_ref": row["source_ref"] if "source_ref" in keys else "",
            "weight": float(row["weight"] or 1.0),
            "created_at": float(row["created_at"] or 0.0),
        }

    @staticmethod
    def _guardrail_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"] if "tenant_id" in keys else "",
            "scope": row["scope"] or "global",
            "project": row["project"] if "project" in keys else "",
            "entity": row["entity"] or "",
            "rule": row["rule"] or "",
            "severity": row["severity"] or "hard",
            "evidence_ref": row["evidence_ref"] or "",
            "status": row["status"] or "active",
            "valid_from": row["valid_from"],
            "valid_until": row["valid_until"],
            "hit_count": int(row["hit_count"] or 0),
            "last_hit_at": row["last_hit_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _upsert_entity_locked(
        self, key: str, kind: str = "unknown", source_ref: str = "",
        tenant_id: str = "",
    ) -> sqlite3.Row:
        now_s = _utc_iso()
        kind_s = str(kind or "unknown").strip().lower() or "unknown"
        src = str(source_ref or "").strip()[:500]
        tenant_s = str(tenant_id or "")[:200]
        row = self._conn.execute(
            "SELECT * FROM kg_entities WHERE canonical_key=?", (key,)
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO kg_entities(canonical_key, tenant_id, kind, name, summary,"
                " status, source_ref, created_at, updated_at, last_accessed_at, access_count)"
                " VALUES(?,?,?,?,'','active',?,?,?,NULL,0)",
                (key, tenant_s, kind_s, key, src, now_s, now_s),
            )
            return self._conn.execute(
                "SELECT * FROM kg_entities WHERE canonical_key=?", (key,)
            ).fetchone()
        existing_tenant = str(row["tenant_id"] or "")
        if existing_tenant and existing_tenant != tenant_s:
            # Entity metadata is tenant-scoped. Another tenant's row must never
            # leak through this tenant's graph/context views.
            return row
        if not existing_tenant and tenant_s:
            self._conn.execute(
                "UPDATE kg_entities SET tenant_id=? WHERE canonical_key=?",
                (tenant_s, key),
            )
        new_kind = str(row["kind"] or "unknown")
        if new_kind == "unknown" and kind_s != "unknown":
            new_kind = kind_s
        new_src = str(row["source_ref"] or src)[:500]
        new_name = str(row["name"] or key)[:500]
        self._conn.execute(
            "UPDATE kg_entities SET kind=?, name=?, source_ref=?, updated_at=?"
            " WHERE canonical_key=? AND tenant_id=?",
            (new_kind, new_name, new_src, now_s, key, tenant_s),
        )
        return self._conn.execute(
            "SELECT * FROM kg_entities WHERE canonical_key=? AND tenant_id=?",
            (key, tenant_s),
        ).fetchone()

    def note_fact(
        self,
        *,
        tenant_id: str,
        src: str,
        relation: str,
        dst: str,
        fact: str,
        project_id: str = "",
        source_ref: str = "",
        confidence: Any = 0.8,
        src_kind: str = "unknown",
        dst_kind: str = "unknown",
        actor: str = "",
    ) -> dict[str, Any]:
        """Bi-temporally note one directed entity relation triple."""
        src_n = _norm_key(src)
        dst_n = _norm_key(dst)
        rel_n = _norm_key(relation)
        fact_s = str(fact or "").strip()
        if not src_n or not dst_n or not rel_n:
            raise ValueError("src, relation and dst are required")
        if not fact_s:
            raise ValueError("fact must not be empty")
        conf = _clamp_confidence(confidence, 0.8)
        source_s = str(source_ref or "").strip()[:500]
        actor_s = str(actor or "")[:200]
        now = time.time()
        now_s = _utc_iso(now)
        with self._lock, self._conn:
            src_row = self._upsert_entity_locked(src_n, src_kind, source_s, tenant_id)
            dst_row = self._upsert_entity_locked(dst_n, dst_kind, source_s, tenant_id)
            previous = self._conn.execute(
                "SELECT rowid, * FROM kg_edges WHERE tenant_id=? AND src_entity=?"
                " AND relation=? AND dst_entity=? AND valid_until IS NULL"
                " AND src_entity<>''",
                (tenant_id, src_n, rel_n, dst_n),
            ).fetchall()
            superseded_ids: list[int] = []
            for old in previous:
                self._conn.execute(
                    "UPDATE kg_edges SET valid_until=? WHERE rowid=?",
                    (now_s, int(old["rowid"])),
                )
                superseded_ids.append(int(old["rowid"]))
                self._log_mutation_locked(
                    action="kg_supersede", record_id=str(int(old["rowid"])),
                    old_id=str(int(old["rowid"])), actor=actor_s,
                    entity=src_n, attr=rel_n,
                    old_val=old["fact"] or "", new_val=fact_s,
                    reason="superseded_triple", source_ref=source_s, ts=now,
                    tenant_id=tenant_id,
                )
            cursor = self._conn.execute(
                "INSERT INTO kg_edges(tenant_id, project_id, src_id, dst_id,"
                " relation, weight, created_at, src_entity, dst_entity, fact,"
                " valid_from, valid_until, recorded_at, confidence, source_ref)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?)",
                (
                    tenant_id, str(project_id or ""), src_n, dst_n,
                    rel_n, 1.0, now, src_n, dst_n, fact_s,
                    now_s, now_s, conf, source_s,
                ),
            )
            edge_rowid = int(cursor.lastrowid or 0)
            self._log_mutation_locked(
                action="kg_note_fact", record_id=str(edge_rowid), old_id=None,
                actor=actor_s, entity=src_n, attr=rel_n, old_val=None,
                new_val=fact_s, reason="note_fact", source_ref=source_s, ts=now,
                tenant_id=tenant_id,
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor_s, action="note_fact",
                target=f"{src_n}|{rel_n}|{dst_n}",
                detail={
                    "src": src_n, "relation": rel_n, "dst": dst_n,
                    "source_ref": source_s, "confidence": conf,
                    "superseded_ids": superseded_ids,
                },
                ts=now,
            )
            edge_row = self._conn.execute(
                "SELECT rowid, * FROM kg_edges WHERE rowid=?", (edge_rowid,)
            ).fetchone()
        return {
            "ok": True,
            "edge_id": edge_rowid,
            "src": src_n,
            "dst": dst_n,
            "src_entity": src_n,
            "dst_entity": dst_n,
            "relation": rel_n,
            "fact": fact_s,
            "source_ref": source_s,
            "confidence": conf,
            "valid_from": now_s,
            "valid_until": None,
            "recorded_at": now_s,
            "superseded_ids": superseded_ids,
            "src_entity_record": self._entity_to_dict(src_row),
            "dst_entity_record": self._entity_to_dict(dst_row),
            "entities": [
                self._entity_to_dict(src_row),
                self._entity_to_dict(dst_row),
            ],
            "edge": self._kg_edge_to_dict(edge_row) if edge_row else None,
            "tenant_id": tenant_id,
        }

    def kg_impact(
        self,
        *,
        tenant_id: str,
        entity: str,
        depth: Any = 1,
        project_id: str = "",
    ) -> dict[str, Any]:
        norm = _norm_key(entity)
        if not norm:
            raise ValueError("entity is required")
        try:
            depth_n = int(depth)
        except (TypeError, ValueError):
            depth_n = 1
        depth_n = max(1, min(2, depth_n))
        with self._lock:
            reach_rows = self._conn.execute(
                "WITH RECURSIVE reach(entity, depth) AS ("
                " SELECT ?, 0"
                " UNION"
                " SELECT CASE WHEN e.src_entity = reach.entity THEN e.dst_entity"
                " ELSE e.src_entity END, reach.depth + 1"
                " FROM reach JOIN kg_edges e"
                " ON (e.src_entity = reach.entity OR e.dst_entity = reach.entity)"
                " WHERE e.tenant_id=? AND e.valid_until IS NULL"
                " AND COALESCE(e.src_entity,'')<>'' AND COALESCE(e.dst_entity,'')<>''"
                " AND reach.depth < ?"
                ") SELECT entity, MIN(depth) AS depth FROM reach GROUP BY entity",
                (norm, tenant_id, depth_n),
            ).fetchall()
            depths: dict[str, int] = {norm: 0}
            for r in reach_rows:
                key = str(r["entity"] or "")
                if key:
                    prev = depths.get(key, int(r["depth"] or 0))
                    depths[key] = min(prev, int(r["depth"] or 0))
            node_keys = sorted(depths.keys())
            node_rows: dict[str, sqlite3.Row] = {}
            if node_keys:
                placeholders = ",".join("?" for _ in node_keys)
                for r in self._conn.execute(
                    f"SELECT * FROM kg_entities WHERE tenant_id=? "
                    f"AND canonical_key IN ({placeholders})",
                    [tenant_id, *node_keys],
                ).fetchall():
                    node_rows[r["canonical_key"]] = r
            node_set = set(node_keys)
            nodes: list[dict[str, Any]] = []
            for key in node_keys:
                rec = self._entity_to_dict(node_rows.get(key))
                if not rec:
                    rec = {
                        "canonical_key": key, "kind": "unknown", "name": key,
                        "summary": "", "status": "active", "source_ref": "",
                        "created_at": None, "updated_at": None,
                        "last_accessed_at": None, "access_count": 0,
                    }
                rec["depth"] = depths.get(key, depth_n)
                nodes.append(rec)
            nodes.sort(
                key=lambda n: (
                    0 if n["canonical_key"] == norm else 1,
                    n["depth"],
                    n["canonical_key"],
                )
            )
            edges: list[dict[str, Any]] = []
            if node_keys:
                if len(node_keys) <= 400:
                    ph = ",".join("?" for _ in node_keys)
                    edge_rows = self._conn.execute(
                        "SELECT rowid, * FROM kg_edges WHERE tenant_id=? "
                        "AND valid_until IS NULL AND src_entity IN (" + ph + ") "
                        "AND dst_entity IN (" + ph + ") ORDER BY rowid",
                        [tenant_id, *node_keys, *node_keys],
                    ).fetchall()
                else:
                    edge_rows = [
                        r for r in self._conn.execute(
                            "SELECT rowid, * FROM kg_edges WHERE tenant_id=?"
                            " AND valid_until IS NULL",
                            (tenant_id,),
                        ).fetchall()
                        if (r["src_entity"] in node_set and r["dst_entity"] in node_set)
                    ]
                edges = [self._kg_edge_to_dict(r) for r in edge_rows]
            inbound_count = int(self._conn.execute(
                "SELECT COUNT(1) FROM kg_edges WHERE tenant_id=? AND valid_until IS NULL"
                " AND dst_entity=? AND src_entity<>''",
                (tenant_id, norm),
            ).fetchone()[0])
            outbound_count = int(self._conn.execute(
                "SELECT COUNT(1) FROM kg_edges WHERE tenant_id=? AND valid_until IS NULL"
                " AND src_entity=? AND dst_entity<>''",
                (tenant_id, norm),
            ).fetchone()[0])
        source_refs = _unique_nonempty(
            [*[e.get("source_ref") for e in edges],
             *[n.get("source_ref") for n in nodes if n.get("canonical_key") == norm]]
        )
        return {
            "ok": True,
            "entity": norm,
            "depth": depth_n,
            "nodes": nodes,
            "edges": edges,
            "inbound_count": inbound_count,
            "outbound_count": outbound_count,
            "source_refs": source_refs,
            "tenant_id": tenant_id,
        }

    def add_guardrail(
        self,
        *,
        tenant_id: str,
        rule: str,
        scope: str = "",
        project: str = "",
        entity: str = "",
        severity: str = "hard",
        evidence_ref: str = "",
        valid_from: Any = None,
        id: str | None = None,
        actor: str = "",
    ) -> dict[str, Any]:
        rule_s = str(rule or "").strip()
        if not rule_s:
            raise ValueError("rule must not be empty")
        project_s = str(project or "").strip()[:500]
        entity_s = _norm_key(entity)
        scope_s = str(scope or "").strip().lower()
        if not scope_s:
            if entity_s:
                scope_s = "entity"
            elif project_s:
                scope_s = "project"
            else:
                scope_s = "global"
        sev_s = str(severity or "hard").strip().lower() or "hard"
        ev_s = str(evidence_ref or "").strip()[:500]
        gid = str(id or "").strip() or uuid.uuid4().hex
        now_s = _utc_iso()
        vf = str(valid_from).strip() if valid_from not in (None, "") else now_s
        actor_s = str(actor or "")[:200]
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO guardrails(id, tenant_id, scope, project, entity, rule,"
                " severity, evidence_ref, status, valid_from, valid_until, hit_count,"
                " last_hit_at, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,'active',?,NULL,0,NULL,?,?)",
                (
                    gid, tenant_id, scope_s, project_s, entity_s, rule_s,
                    sev_s, ev_s, vf, now_s, now_s,
                ),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor_s, action="add_guardrail",
                target=gid,
                detail={
                    "scope": scope_s, "project": project_s,
                    "entity": entity_s, "severity": sev_s,
                },
                ts=time.time(),
            )
            row = self._conn.execute(
                "SELECT * FROM guardrails WHERE id=?", (gid,)
            ).fetchone()
        return {"ok": True, "guardrail": self._guardrail_to_dict(row)}

    def _query_active_guardrails_locked(
        self, tenant_id: str, *, scope: str = "", project: str = "",
        entity: str = "", include_inactive: bool = False,
        match_context: bool = False,
    ) -> list[sqlite3.Row]:
        now_s = _utc_iso()
        conds = ["tenant_id=?"]
        params: list[Any] = [tenant_id]
        if not include_inactive:
            conds.append("COALESCE(status,'active')='active'")
            conds.append("(valid_until IS NULL)")
            conds.append("(valid_from IS NULL OR valid_from='' OR valid_from <= ?)")
            params.append(now_s)
        scope_s = str(scope or "").strip().lower()
        project_s = str(project or "").strip()
        entity_s = _norm_key(entity)
        if match_context:
            parts = ["scope='global'"]
            p: list[Any] = []
            if project_s:
                parts.append("(scope='project' AND (project='' OR project=?))")
                p.append(project_s)
            else:
                parts.append("(scope='project' AND COALESCE(project,'')='')")
            if entity_s:
                parts.append("(entity<>'' AND entity=?)")
                p.append(entity_s)
                parts.append("(scope='entity' AND (entity='' OR entity=?))")
                p.append(entity_s)
            else:
                parts.append("(scope='entity' AND COALESCE(entity,'')='')")
            conds.append("(" + " OR ".join(parts) + ")")
            params.extend(p)
            if scope_s and scope_s != "all":
                conds.append("(scope='global' OR scope=?)")
                params.append(scope_s)
        else:
            if scope_s and scope_s != "all":
                conds.append("scope=?")
                params.append(scope_s)
            if project_s:
                conds.append("(COALESCE(project,'')='' OR project=?)")
                params.append(project_s)
            if entity_s:
                conds.append("(COALESCE(entity,'')='' OR entity=?)")
                params.append(entity_s)
        where = " AND ".join(conds)
        rows = self._conn.execute(
            f"SELECT * FROM guardrails WHERE {where}"
            " ORDER BY CASE lower(COALESCE(severity,'hard')) WHEN 'hard' THEN 0"
            " WHEN 'soft' THEN 1 ELSE 2 END, COALESCE(created_at,'') DESC, id",
            params,
        ).fetchall()
        return list(rows)

    def list_guardrails(
        self, *, tenant_id: str, scope: str = "", project: str = "",
        entity: str = "", include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._query_active_guardrails_locked(
                tenant_id, scope=scope, project=project, entity=entity,
                include_inactive=include_inactive, match_context=False,
            )
        return [self._guardrail_to_dict(r) for r in rows]

    def guardrail_check(
        self, *, tenant_id: str, project: str = "", entity: str = "",
        scope: str = "", actor: str = "",
    ) -> dict[str, Any]:
        now_s = _utc_iso()
        now_ts = time.time()
        with self._lock, self._conn:
            rows = self._query_active_guardrails_locked(
                tenant_id, scope=scope, project=project, entity=entity,
                match_context=True,
            )
            matched_ids: list[str] = []
            for r in rows:
                self._conn.execute(
                    "UPDATE guardrails SET hit_count=COALESCE(hit_count,0)+1,"
                    " last_hit_at=?, updated_at=? WHERE id=?",
                    (now_s, now_s, r["id"]),
                )
                matched_ids.append(r["id"])
            hits = []
            for r in rows:
                item = self._guardrail_to_dict(r)
                item["hit_count"] = int(item.get("hit_count") or 0) + 1
                item["last_hit_at"] = now_s
                hits.append(item)
            self._log_audit_locked(
                tenant_id=tenant_id, actor=str(actor or "")[:200],
                action="guardrail_check",
                target=_norm_key(entity) or str(project or "") or "global",
                detail={
                    "project": project, "entity": _norm_key(entity),
                    "matched": len(hits), "guardrail_ids": matched_ids,
                },
                ts=now_ts,
            )
        return {
            "ok": True,
            "matched": len(hits),
            "count": len(hits),
            "guardrails": hits,
            "hits": hits,
        }

    def _resolve_scope_binding_locked(
        self, project: str, entity: str, cwd: str
    ) -> tuple[str, str, dict[str, Any]]:
        candidates: list[str] = []
        cwd_s = str(cwd or "").strip()
        if cwd_s:
            candidates.append(cwd_s)
            base = Path(cwd_s).name.strip()
            if base and base not in candidates:
                candidates.append(base)
        for value in (project, entity):
            text = str(value or "").strip()
            if text and text not in candidates:
                candidates.append(text)
        binding = None
        basis = ""
        for cand in candidates:
            row = self._conn.execute(
                "SELECT * FROM scope_bindings WHERE external_id=? ORDER BY id LIMIT 1",
                (cand,),
            ).fetchone()
            if row is not None:
                binding = row
                basis = "external_id"
                break
        if binding is None:
            for cand in candidates:
                row = self._conn.execute(
                    "SELECT * FROM scope_bindings WHERE scope_id=? ORDER BY id LIMIT 1",
                    (cand,),
                ).fetchone()
                if row is not None:
                    binding = row
                    basis = "scope_id"
                    break
        resolved: dict[str, Any] = {"matched": bool(binding), "basis": basis}
        project_out = str(project or "").strip()
        entity_out = _norm_key(entity)
        if binding is not None:
            scope_id = str(binding["scope_id"] or "").strip()
            kind = str(binding["kind"] or "").strip().lower()
            external = str(binding["external_id"] or "").strip()
            resolved.update({
                "binding_id": int(binding["id"]),
                "integration": binding["integration"],
                "kind": binding["kind"],
                "external_id": external,
                "scope_id": scope_id,
            })
            if not project_out:
                project_out = scope_id
            if not entity_out:
                if kind in {"entity", "agent", "service"} and external and "/" not in external:
                    entity_out = _norm_key(external)
                else:
                    entity_out = _norm_key(scope_id)
        return project_out, entity_out, resolved

    @staticmethod
    def _pack_text(
        *, entity: str, project: str, entity_rec: dict[str, Any],
        edges: list[dict[str, Any]], guardrails: list[dict[str, Any]],
        memories: list[dict[str, Any]], source_refs: list[str],
    ) -> str:
        lines: list[str] = []
        total = 0
        max_lines = 10
        max_chars = 1000

        def add_line(text: str) -> bool:
            nonlocal total
            if len(lines) >= max_lines:
                return False
            line = str(text or "").strip().replace("\r", " ").replace("\n", " ")
            if not line:
                return True
            sep = 1 if lines else 0
            budget = max_chars - total - sep
            if budget <= 0:
                return False
            if len(line) > budget:
                if budget <= 1:
                    return False
                line = line[: max(0, budget - 1)] + "..."
            lines.append(line)
            total += sep + len(line)
            return True

        ent_parts = [f"Entity: {entity} ({entity_rec.get('kind') or 'unknown'})"]
        if entity_rec.get("summary"):
            ent_parts.append(str(entity_rec["summary"]))
        if entity_rec.get("source_ref"):
            ent_parts.append(f"[{entity_rec['source_ref']}]")
        add_line(" ".join(ent_parts))
        for edge in edges:
            line = (
                f"Edge: {edge.get('src_entity') or edge.get('src')} "
                f"--{edge.get('relation')}({edge.get('confidence', 0.8)})--> "
                f"{edge.get('dst_entity') or edge.get('dst')}: {edge.get('fact') or ''}"
            )
            if edge.get("source_ref"):
                line += f" [{edge['source_ref']}]"
            if not add_line(line):
                break
        for g in guardrails:
            line = f"Guardrail[{g.get('severity') or 'hard'}]: {g.get('rule') or ''}"
            if g.get("entity"):
                line += f" @{g['entity']}"
            if g.get("evidence_ref"):
                line += f" [{g['evidence_ref']}]"
            if not add_line(line):
                break
        for m in memories:
            text = str(m.get("val") or m.get("text") or "").strip()
            tag = ""
            if m.get("entity") and m.get("attr"):
                tag = f" ({m['entity']}.{m['attr']})"
            line = f"Memory{tag}: {text}"
            source = m.get("source_ref") or ""
            if source:
                line += f" [{source}]"
            if not add_line(line):
                break
        if source_refs:
            add_line("Sources: " + ", ".join(source_refs))
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[:max_chars]
        return text

    def context_pack(
        self,
        *,
        tenant_id: str,
        project: str = "",
        entity: str = "",
        cwd: str = "",
        default_project: str = "",
        actor: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        now_s = _utc_iso(now)
        with self._lock, self._conn:
            project_r, entity_r, resolved = self._resolve_scope_binding_locked(
                project, entity, cwd
            )
            if not project_r:
                project_r = str(default_project or "").strip()
            if not entity_r:
                entity_r = _norm_key(project_r)
            ent_row = self._conn.execute(
                "SELECT * FROM kg_entities WHERE canonical_key=? AND tenant_id=?",
                (entity_r, tenant_id),
            ).fetchone()
            ent_dict = self._entity_to_dict(ent_row)
            if not ent_dict:
                ent_dict = {
                    "canonical_key": entity_r, "kind": "unknown", "name": entity_r,
                    "summary": "", "status": "unknown", "source_ref": "",
                    "created_at": None, "updated_at": None,
                    "last_accessed_at": None, "access_count": 0,
                }
            else:
                self._conn.execute(
                    "UPDATE kg_entities SET access_count=COALESCE(access_count,0)+1,"
                    " last_accessed_at=? WHERE canonical_key=? AND tenant_id=?",
                    (now_s, entity_r, tenant_id),
                )
                ent_dict["access_count"] = int(ent_dict.get("access_count") or 0) + 1
                ent_dict["last_accessed_at"] = now_s
            edge_rows = self._conn.execute(
                "SELECT rowid, * FROM kg_edges WHERE tenant_id=? AND valid_until IS NULL"
                " AND COALESCE(src_entity,'')<>'' AND COALESCE(dst_entity,'')<>''"
                " AND (src_entity=? OR dst_entity=?) ORDER BY rowid LIMIT 50",
                (tenant_id, entity_r, entity_r),
            ).fetchall()
            edges = [self._kg_edge_to_dict(r) for r in edge_rows]
            guard_rows = self._query_active_guardrails_locked(
                tenant_id, project=project_r, entity=entity_r, match_context=True
            )
            for r in guard_rows:
                self._conn.execute(
                    "UPDATE guardrails SET hit_count=COALESCE(hit_count,0)+1,"
                    " last_hit_at=?, updated_at=? WHERE id=?",
                    (now_s, now_s, r["id"]),
                )
            guardrails = []
            for r in guard_rows:
                g = self._guardrail_to_dict(r)
                g["hit_count"] = int(g.get("hit_count") or 0) + 1
                g["last_hit_at"] = now_s
                guardrails.append(g)
            mem_conds = [
                "deleted=0", "valid_until IS NULL", "COALESCE(archived,0)=0",
                "tenant_id=?",
            ]
            mem_params: list[Any] = [tenant_id]
            if project_r and entity_r:
                mem_conds.append("(project_id=? OR entity=?)")
                mem_params.extend([project_r, entity_r])
            elif project_r:
                mem_conds.append("project_id=?")
                mem_params.append(project_r)
            elif entity_r:
                mem_conds.append("entity=?")
                mem_params.append(entity_r)
            priority = (
                "CASE WHEN entity=? AND COALESCE(attr,'')<>'' THEN 0"
                " WHEN COALESCE(attr,'')<>'' THEN 1"
                " WHEN entity=? THEN 2 ELSE 3 END"
            )
            mem_rows = self._conn.execute(
                "SELECT * FROM memory WHERE " + " AND ".join(mem_conds)
                + " ORDER BY " + priority
                + ", COALESCE(importance,0.5) DESC, COALESCE(access_count,0) DESC,"
                " updated_at DESC LIMIT 5",
                [*mem_params, entity_r, entity_r],
            ).fetchall()
            memories: list[dict[str, Any]] = []
            for row in mem_rows:
                self._conn.execute(
                    "UPDATE memory SET access_count=COALESCE(access_count,0)+1,"
                    " last_accessed_at=? WHERE id=? AND tenant_id=?",
                    (now, row["id"], tenant_id),
                )
                item = self._row_to_item(row)
                item["access_count"] = int(item.get("access_count") or 0) + 1
                item["last_accessed_at"] = float(now)
                memories.append(item)
            source_refs = _unique_nonempty([
                ent_dict.get("source_ref"),
                *[e.get("source_ref") for e in edges],
                *[g.get("evidence_ref") for g in guardrails],
                *[m.get("source_ref") for m in memories],
            ])
            pack_text = self._pack_text(
                entity=_norm_key(entity_r), project=project_r,
                entity_rec=ent_dict, edges=edges, guardrails=guardrails,
                memories=memories, source_refs=source_refs,
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=str(actor or "")[:200],
                action="context_pack",
                target=_norm_key(entity_r) or project_r or "global",
                detail={
                    "project": project_r, "entity": _norm_key(entity_r),
                    "edges": len(edges), "guardrails": len(guardrails),
                    "memories": len(memories), "pack_chars": len(pack_text),
                },
                ts=now,
            )
        return {
            "ok": True,
            "tenant_id": tenant_id,
            "project": project_r,
            "entity": _norm_key(entity_r),
            "cwd": str(cwd or ""),
            "resolved": resolved,
            "resolved_from": resolved,
            "entity_detail": ent_dict,
            "edges": edges,
            "guardrails": guardrails,
            "memories": memories,
            "source_refs": source_refs,
            "pack_text": pack_text,
            "counts": {
                "edges": len(edges), "guardrails": len(guardrails),
                "memories": len(memories), "source_refs": len(source_refs),
                "pack_lines": len(pack_text.splitlines()),
                "pack_chars": len(pack_text),
            },
        }

    def graph(self, tenant_id: str) -> dict[str, Any]:
        now_s = _utc_iso()
        with self._lock:
            entity_rows = self._conn.execute(
                "SELECT * FROM kg_entities WHERE tenant_id=?"
                " AND COALESCE(status,'active')='active'"
                " ORDER BY canonical_key LIMIT 2000",
                (tenant_id,),
            ).fetchall()
            edge_rows = self._conn.execute(
                "SELECT rowid, * FROM kg_edges WHERE tenant_id=? AND valid_until IS NULL"
                " AND COALESCE(src_entity,'')<>'' AND COALESCE(dst_entity,'')<>''"
                " ORDER BY rowid LIMIT 4000",
                (tenant_id,),
            ).fetchall()
            total_edges = int(self._conn.execute(
                "SELECT COUNT(1) FROM kg_edges WHERE tenant_id=?", (tenant_id,)
            ).fetchone()[0])
            guard_rows = self._conn.execute(
                "SELECT * FROM guardrails WHERE tenant_id=?", (tenant_id,)
            ).fetchall()
            mem_count = int(self._conn.execute(
                "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND deleted=0"
                " AND valid_until IS NULL AND COALESCE(archived,0)=0",
                (tenant_id,),
            ).fetchone()[0])
        edges = [self._kg_edge_to_dict(r) for r in edge_rows]
        degree: dict[str, int] = {}
        for e in edges:
            degree[e["src_entity"]] = degree.get(e["src_entity"], 0) + 1
            degree[e["dst_entity"]] = degree.get(e["dst_entity"], 0) + 1
        nodes: list[dict[str, Any]] = []
        known: set[str] = set()
        for r in entity_rows:
            item = self._entity_to_dict(r)
            item["degree"] = degree.get(item["canonical_key"], 0)
            nodes.append(item)
            known.add(item["canonical_key"])
        for key in sorted(set(degree.keys()) - known):
            nodes.append({
                "canonical_key": key, "kind": "unknown", "name": key,
                "summary": "", "status": "active", "source_ref": "",
                "created_at": None, "updated_at": None,
                "last_accessed_at": None, "access_count": 0,
                "degree": degree.get(key, 0),
            })
        guard_counts: dict[str, Any] = {
            "total": len(guard_rows),
            "active": 0,
            "by_severity": {},
            "by_scope": {},
        }
        for r in guard_rows:
            status = str(r["status"] or "active").lower()
            if status != "active" or r["valid_until"]:
                continue
            if r["valid_from"] and str(r["valid_from"]) > now_s:
                continue
            guard_counts["active"] += 1
            sev = str(r["severity"] or "hard").lower()
            guard_counts["by_severity"][sev] = guard_counts["by_severity"].get(sev, 0) + 1
            sc = str(r["scope"] or "global").lower()
            guard_counts["by_scope"][sc] = guard_counts["by_scope"].get(sc, 0) + 1
        return {
            "ok": True,
            "nodes": nodes,
            "edges": edges,
            "guardrail_counts": guard_counts,
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "active_edge_count": len(edges),
                "total_edge_count": total_edges,
                "guardrail_count": int(guard_counts["total"]),
                "active_guardrail_count": int(guard_counts["active"]),
                "memory_count": mem_count,
            },
        }

    def lint(self, tenant_id: str) -> dict[str, Any]:
        now = time.time()
        now_s = _utc_iso(now)
        cutoff_s = _utc_iso(now - 90 * 86400)
        with self._lock:
            orphan_rows = self._conn.execute(
                "SELECT * FROM kg_entities e WHERE e.tenant_id=?"
                " AND COALESCE(e.status,'active')='active'"
                " AND NOT EXISTS (SELECT 1 FROM kg_edges g WHERE g.tenant_id=?"
                " AND g.valid_until IS NULL AND (g.src_entity=e.canonical_key"
                " OR g.dst_entity=e.canonical_key)) ORDER BY e.canonical_key LIMIT 200",
                (tenant_id, tenant_id),
            ).fetchall()
            orphan_entities = [self._entity_to_dict(r) for r in orphan_rows]
            long_rows = self._conn.execute(
                "SELECT id FROM memory WHERE tenant_id=? AND deleted=0"
                " AND valid_until IS NULL AND COALESCE(archived,0)=0"
                " AND length(text) > 300"
                " AND (COALESCE(entity,'')='' OR COALESCE(attr,'')='')"
                " ORDER BY created_at DESC LIMIT 200",
                (tenant_id,),
            ).fetchall()
            long_count = int(self._conn.execute(
                "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND deleted=0"
                " AND valid_until IS NULL AND COALESCE(archived,0)=0"
                " AND length(text) > 300"
                " AND (COALESCE(entity,'')='' OR COALESCE(attr,'')='')",
                (tenant_id,),
            ).fetchone()[0])
            missing_count = int(self._conn.execute(
                "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND deleted=0"
                " AND valid_until IS NULL AND COALESCE(archived,0)=0"
                " AND COALESCE(source_ref,'')=''",
                (tenant_id,),
            ).fetchone()[0])
            missing_ids = [
                r["id"] for r in self._conn.execute(
                    "SELECT id FROM memory WHERE tenant_id=? AND deleted=0"
                    " AND valid_until IS NULL AND COALESCE(archived,0)=0"
                    " AND COALESCE(source_ref,'')='' ORDER BY created_at DESC LIMIT 100",
                    (tenant_id,),
                ).fetchall()
            ]
            stale_rows = self._conn.execute(
                "SELECT * FROM guardrails WHERE tenant_id=?"
                " AND COALESCE(status,'active')='active' AND valid_until IS NULL"
                " AND COALESCE(hit_count,0)=0 AND COALESCE(created_at,'')<>''"
                " AND created_at < ? ORDER BY created_at",
                (tenant_id, cutoff_s),
            ).fetchall()
            stale = [self._guardrail_to_dict(r) for r in stale_rows]
            ent_rows = self._conn.execute(
                "SELECT canonical_key, name FROM kg_entities WHERE tenant_id=?"
                " AND COALESCE(status,'active')='active' ORDER BY canonical_key",
                (tenant_id,),
            ).fetchall()

        def norm_text(value: Any) -> str:
            return re.sub(r"[^\w\u4e00-\u9fff]+", "", str(value or "").lower())

        groups: dict[str, set[str]] = {}
        key_names: list[tuple[str, str]] = []
        for r in ent_rows:
            key = str(r["canonical_key"] or "")
            name = str(r["name"] or "")
            variants = {norm_text(key)}
            if name:
                variants.add(norm_text(name))
            for variant in variants:
                if variant:
                    groups.setdefault(variant, set()).add(key)
            key_names.append((key, norm_text(key) or norm_text(name)))
        dupes: list[dict[str, Any]] = []
        seen_sets: set[tuple[str, ...]] = set()
        for norm, keys in groups.items():
            if len(keys) > 1:
                ordered = tuple(sorted(keys))
                if ordered not in seen_sets:
                    seen_sets.add(ordered)
                    dupes.append({"normalized": norm, "keys": list(ordered)})
        for i in range(len(key_names)):
            k1, n1 = key_names[i]
            for j in range(i + 1, len(key_names)):
                k2, n2 = key_names[j]
                if not n1 or not n2 or k1 == k2:
                    continue
                if min(len(n1), len(n2)) >= 4 and SequenceMatcher(None, n1, n2).ratio() >= 0.92:
                    ordered = tuple(sorted([k1, k2]))
                    if ordered not in seen_sets:
                        seen_sets.add(ordered)
                        dupes.append({
                            "normalized": n1 if len(n1) <= len(n2) else n2,
                            "keys": list(ordered),
                        })
        return {
            "ok": True,
            "generated_at": now_s,
            "orphan_entities": orphan_entities,
            "orphan_entity_count": len(orphan_entities),
            "long_prose_memories": {
                "count": len(long_rows),
                "sample_ids": [r["id"] for r in long_rows[:50]],
            },
            "long_prose_memory_count": long_count,
            "missing_source_ref": {
                "count": missing_count,
                "sample_ids": missing_ids,
            },
            "missing_source_ref_count": missing_count,
            "stale_guardrails": stale,
            "zero_hit_guardrails_older_than_90d": stale,
            "stale_guardrail_count": len(stale),
            "duplicate_entity_candidates": dupes,
            "duplicate_entity_candidate_count": len(dupes),
        }
