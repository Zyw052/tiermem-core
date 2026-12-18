"""Single-file SQLite memory engine.

Design
------
* One database file (default ``data/tiermem.db``) in WAL mode.
* FTS5 + BM25 lexical ranking; CJK text is segmented into single characters so
  ``unicode61`` can index Chinese reliably.
* Time decay (half-life, configurable) and a lightweight 1-hop knowledge graph
  (``kg_edges``) fold into the final score.
* Optional external embedding vectors are stored as float32 BLOBs; cosine rerank
  is pure Python. No external vector database and no numpy dependency.
* Scopes: ``global`` (whole tenant), ``project`` (same project), ``agent``
  (same project + agent). A wider scope is always visible to a narrower caller.
"""
from __future__ import annotations

import array
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .kg import KnowledgeMixin

logger = logging.getLogger("tiermem.db")

SCOPES = ("global", "project", "agent")
SCOPE_RANK = {"global": 0, "project": 1, "agent": 2}
_MAX_TAGS = 32
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")


# --------------------------------------------------------------------- utils
def tokenize_text(text: str) -> str:
    """Segment CJK per character and ASCII per word, joined by spaces."""
    out: list[str] = []
    buf: list[str] = []
    for ch in str(text or ""):
        if _CJK.match(ch):
            if buf:
                out.append("".join(buf))
                buf = []
            out.append(ch)
        elif ch.isalnum() or ch in "_-":
            buf.append(ch.lower())
        else:
            if buf:
                out.append("".join(buf))
                buf = []
    if buf:
        out.append("".join(buf))
    seen: set[str] = set()
    uniq: list[str] = []
    for token in out:
        if token and token not in seen:
            seen.add(token)
            uniq.append(token)
    return " ".join(uniq)


def match_expr(query: str, max_tokens: int = 64) -> str:
    tokens = tokenize_text(query).split()[:max_tokens]
    if not tokens:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def pack_vector(vector: Sequence[float]) -> bytes:
    return array.array("f", [float(x) for x in vector]).tobytes()


def unpack_vector(blob: Any) -> list[float]:
    if not blob:
        return []
    try:
        arr = array.array("f")
        arr.frombytes(bytes(blob))
        return list(arr)
    except (ValueError, TypeError):
        return []


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def _tags_csv(tags: Any) -> str:
    if tags is None:
        return ""
    if isinstance(tags, str):
        parts = re.split(r"[,，\s]+", tags)
    else:
        parts = [str(t) for t in tags]
    cleaned: list[str] = []
    seen: set[str] = set()
    for part in parts:
        tag = part.strip()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
        if len(cleaned) >= _MAX_TAGS:
            break
    return ",".join(cleaned)


def _valid_scope(scope: str) -> str:
    value = str(scope or "").strip().lower()
    if value not in SCOPE_RANK:
        raise ValueError(f"invalid scope: {scope!r} (expected global|project|agent)")
    return value


def _json_list(raw: Any, *, field: str, strings: bool = False) -> list[Any]:
    if raw is None or raw == "":
        return []
    value = raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{field} must be a JSON array") from exc
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a JSON array")
    if strings:
        out: list[str] = []
        for item in value:
            text = str(item or "").strip()
            if text and text not in out:
                out.append(text)
        return out
    return list(value)


def _valid_layer(value: Any) -> str:
    layer = str(value or "").strip().upper()
    if layer not in {"L1", "L2", "L3"}:
        raise ValueError("max_layer must be L1, L2 or L3")
    return layer


def _db_bool(value: Any) -> int:
    if isinstance(value, str):
        return int(value.strip().lower() in {"1", "true", "yes", "on"})
    return int(bool(value))


def _bounded_int(value: Any, *, field: str, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if number < low or number > high:
        raise ValueError(f"{field} must be between {low} and {high}")
    return number


def _normalize_dedupe(text: str) -> str:
    """Normalize whitespace and trailing punctuation for duplicate detection."""
    value = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return value.strip("。.!?！？;；,，、· ")


def _near_exact(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 12:
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.96


_IMPORTANCE_TAGS = re.compile(
    r"(?i)architecture|guardrail|rule|policy|preference|decision|freeze|safety"
)


def _infer_importance(tags_csv: str) -> float:
    return 0.8 if _IMPORTANCE_TAGS.search(str(tags_csv or "")) else 0.5


def _clamp_importance(value: Any, default: float = 0.5) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, min(1.0, num))


def _normalize_evidence_refs(raw: Any) -> list[Any]:
    """Normalize evidence refs from list/JSON/CSV-ish input into a clean list."""
    if raw is None or raw == "":
        return []
    items: list[Any] = []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict) or isinstance(parsed, str):
            items = [parsed]
        else:
            items = [part.strip() for part in re.split(r"[\n,]+", text) if part.strip()]
    elif isinstance(raw, dict):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        items = [str(raw)]
    cleaned: list[Any] = []
    for item in items:
        if isinstance(item, dict):
            cleaned.append(item)
        else:
            value = str(item or "").strip()
            if value:
                cleaned.append(value)
        if len(cleaned) >= 50:
            break
    return cleaned


def _evidence_rows_for(refs: list[Any], now: float) -> list[tuple[Any, ...]]:
    """Map normalized refs to memory_evidence column tuples (without memory id)."""
    rows: list[tuple[Any, ...]] = []
    for ref in refs:
        if isinstance(ref, dict):
            source_type = str(
                ref.get("source_type") or ref.get("type") or "external"
            )[:100]
            source_id = str(
                ref.get("source_id") or ref.get("id") or ref.get("ref") or ""
            )[:500]
            source_revision = str(
                ref.get("source_revision") or ref.get("revision") or ""
            )[:200]
            quote = str(
                ref.get("quote_or_locator")
                or ref.get("quote")
                or ref.get("locator")
                or ""
            )[:1000]
            digest = str(ref.get("digest") or "")
            if not source_id:
                source_id = hashlib.sha256(
                    json.dumps(ref, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:32]
            if not digest:
                digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:32]
        else:
            value = str(ref)
            source_type = "ref"
            source_id = value[:500]
            source_revision = ""
            quote = ""
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]
        rows.append(
            (
                source_type,
                source_id,
                source_revision,
                quote,
                digest[:128],
                now,
            )
        )
    return rows


def lex_absolute_scale(bm25_raw: float) -> float:
    """Absolute monotonic lex score in [0, 1) for a raw FTS5 bm25() rank.

    SQLite FTS5 ``bm25()`` returns negative values where *more negative* is
    more relevant (verified on this host: rank -12.08 beats -3.0 for the same
    query).  The literal ``1/(1+abs(rank))`` therefore inverts the order
    (best doc would score lowest), so the calibrated monotonic form is
    ``abs(rank)/(1+abs(rank)) == 1 - 1/(1+abs(rank))`` for rank < 0.
    Higher relevance yields a higher score, independent of other hits.
    """
    rank = float(bm25_raw or 0.0)
    if rank >= 0:
        return 0.0
    relevance = -rank
    return relevance / (1.0 + relevance)


# Backwards-friendly alias (some callers may look for a short name).
_lex_absolute = lex_absolute_scale


def _decay_value(*, created_at: float, last_accessed_at: Any, importance: float,
                 half_life_days: float, now: float) -> float:
    ref_ts = float(created_at or now)
    if last_accessed_at:
        try:
            ref_ts = max(ref_ts, float(last_accessed_at))
        except (TypeError, ValueError):
            pass
    age_days = max(0.0, float(now) - ref_ts) / 86400.0
    half = float(half_life_days or 30.0) or 30.0
    decay = 0.5 ** (age_days / half)
    if float(importance or 0.0) >= 0.8:
        decay = max(decay, 0.5)
    return max(0.0, min(1.0, decay))


class MemoryEngine(KnowledgeMixin):
    def __init__(
        self, db_path: str | Path, *, half_life_days: float = 30.0,
        acl_mode: str = "shadow",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.half_life_days = float(half_life_days or 30.0)
        mode = str(acl_mode or "shadow").strip().lower()
        self.acl_mode = mode if mode in {"shadow", "enforce", "off"} else "shadow"
        self._lock = threading.RLock()
        new_database = not self.db_path.exists()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._fts = False
        try:
            if os.name != "nt" and new_database:
                os.chmod(self.db_path, 0o600)
            self._init()
        except Exception:
            self._conn.close()
            raise
        if os.name != "nt" and new_database:
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(self.db_path) + suffix)
                if candidate.exists():
                    os.chmod(candidate, 0o600)

    # --------------------------------------------------------------- schema
    def _init(self) -> None:
        with self._lock, self._conn:
            conn = self._conn
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-4096")
            conn.execute("PRAGMA mmap_size=0")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    tenant_id TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT '',
                    agent_id TEXT NOT NULL DEFAULT '',
                    scope TEXT NOT NULL DEFAULT 'agent',
                    user_id TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB,
                    embedding_dim INTEGER NOT NULL DEFAULT 0,
                    hash TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_memory_scope
                    ON memory(tenant_id, project_id, agent_id, scope, deleted);
                CREATE INDEX IF NOT EXISTS idx_memory_created ON memory(created_at);
                CREATE TABLE IF NOT EXISTS kg_edges (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT '',
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    relation TEXT NOT NULL DEFAULT 'relates',
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_kg_src
                    ON kg_edges(tenant_id, project_id, src_id);
                CREATE INDEX IF NOT EXISTS idx_kg_dst
                    ON kg_edges(tenant_id, project_id, dst_id);
                CREATE TABLE IF NOT EXISTS turn_buffer (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT '',
                    agent_id TEXT NOT NULL DEFAULT '',
                    scope TEXT NOT NULL DEFAULT 'agent',
                    user_id TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'user',
                    text TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turn_buffer_tenant
                    ON turn_buffer(tenant_id, rowid);
                """
            )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(memory)").fetchall()
            }
            if "dedupe_key" not in columns:
                conn.execute(
                    "ALTER TABLE memory ADD COLUMN dedupe_key TEXT NOT NULL DEFAULT ''"
                )
                columns.add("dedupe_key")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_dedupe "
                "ON memory(tenant_id, project_id, agent_id, scope, dedupe_key)"
            )
            # --- v2 bi-temporal / scoring migration (idempotent) ---
            _v2_cols = [
                ("valid_from", "ALTER TABLE memory ADD COLUMN valid_from REAL"),
                ("valid_until", "ALTER TABLE memory ADD COLUMN valid_until REAL"),
                ("supersedes_id", "ALTER TABLE memory ADD COLUMN supersedes_id TEXT"),
                ("importance", "ALTER TABLE memory ADD COLUMN importance REAL DEFAULT 0.5"),
                ("access_count", "ALTER TABLE memory ADD COLUMN access_count INTEGER DEFAULT 0"),
                ("last_accessed_at", "ALTER TABLE memory ADD COLUMN last_accessed_at REAL"),
                ("ttl_days", "ALTER TABLE memory ADD COLUMN ttl_days REAL"),
                ("archived", "ALTER TABLE memory ADD COLUMN archived INTEGER DEFAULT 0"),
            ]
            _newly_added: set[str] = set()
            for _col, _ddl in _v2_cols:
                if _col not in columns:
                    conn.execute(_ddl)
                    columns.add(_col)
                    _newly_added.add(_col)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_valid "
                "ON memory(valid_until, archived)"
            )
            # --- v2.1 glass-box migration (idempotent) ---
            _v21_cols = [
                ("entity", "ALTER TABLE memory ADD COLUMN entity TEXT NOT NULL DEFAULT ''"),
                ("attr", "ALTER TABLE memory ADD COLUMN attr TEXT NOT NULL DEFAULT ''"),
                ("val", "ALTER TABLE memory ADD COLUMN val TEXT NOT NULL DEFAULT ''"),
                ("source_ref", "ALTER TABLE memory ADD COLUMN source_ref TEXT NOT NULL DEFAULT ''"),
            ]
            for _col, _ddl in _v21_cols:
                if _col not in columns:
                    conn.execute(_ddl)
                    columns.add(_col)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_entity_attr "
                "ON memory(entity, attr, valid_until, archived)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS mutation_log ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, "
                "action TEXT NOT NULL, record_id TEXT NOT NULL, old_id TEXT, "
                "actor TEXT, entity TEXT, attr TEXT, old_val TEXT, new_val TEXT, "
                "reason TEXT, source_ref TEXT, tenant_id TEXT NOT NULL DEFAULT '')"
            )
            mutation_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(mutation_log)").fetchall()
            }
            if "tenant_id" not in mutation_columns:
                conn.execute(
                    "ALTER TABLE mutation_log ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                "UPDATE mutation_log SET tenant_id=(SELECT m.tenant_id FROM memory m "
                "WHERE m.id=mutation_log.record_id) WHERE COALESCE(tenant_id,'')='' "
                "AND EXISTS(SELECT 1 FROM memory m WHERE m.id=mutation_log.record_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mutation_log_tenant_id "
                "ON mutation_log(tenant_id, id)"
            )
            # --- v3 P0 provenance / review queue migration (idempotent) ---
            _v3_cols = [
                ("revision", "ALTER TABLE memory ADD COLUMN revision INTEGER NOT NULL DEFAULT 1"),
                ("evidence_refs", "ALTER TABLE memory ADD COLUMN evidence_refs TEXT NOT NULL DEFAULT '[]'"),
            ]
            for _col, _ddl in _v3_cols:
                if _col not in columns:
                    conn.execute(_ddl)
                    columns.add(_col)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memory_evidence ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "memory_id TEXT NOT NULL, "
                "memory_revision INTEGER NOT NULL DEFAULT 1, "
                "source_type TEXT NOT NULL DEFAULT '', "
                "source_id TEXT NOT NULL DEFAULT '', "
                "source_revision TEXT NOT NULL DEFAULT '', "
                "quote_or_locator TEXT NOT NULL DEFAULT '', "
                "digest TEXT NOT NULL DEFAULT '', "
                "created_at REAL NOT NULL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_evidence_memory "
                "ON memory_evidence(memory_id, memory_revision)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_evidence_source "
                "ON memory_evidence(source_type, source_id)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS memory_candidates ("
                "candidate_id TEXT PRIMARY KEY, "
                "tenant_id TEXT NOT NULL DEFAULT '', "
                "version INTEGER NOT NULL DEFAULT 1, "
                "family TEXT NOT NULL DEFAULT 'memory', "
                "status TEXT NOT NULL DEFAULT 'pending', "
                "scope TEXT NOT NULL DEFAULT 'agent', "
                "project_id TEXT NOT NULL DEFAULT '', "
                "agent_id TEXT NOT NULL DEFAULT '', "
                "proposal_json TEXT NOT NULL DEFAULT '{}', "
                "evidence_refs_json TEXT NOT NULL DEFAULT '[]', "
                "target_ref TEXT, "
                "reason TEXT NOT NULL DEFAULT '', "
                "decision_reason TEXT NOT NULL DEFAULT '', "
                "created_by TEXT NOT NULL DEFAULT '', "
                "created_at REAL NOT NULL, "
                "decided_by TEXT NOT NULL DEFAULT '', "
                "decided_at REAL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_candidates_status "
                "ON memory_candidates(tenant_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_candidates_scope "
                "ON memory_candidates(tenant_id, scope, project_id, agent_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_candidates_created "
                "ON memory_candidates(created_at)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS audit_log ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts REAL NOT NULL, "
                "tenant_id TEXT NOT NULL DEFAULT '', "
                "actor TEXT NOT NULL DEFAULT '', "
                "action TEXT NOT NULL, "
                "target TEXT NOT NULL DEFAULT '', "
                "detail_json TEXT NOT NULL DEFAULT '{}')"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_log_tenant_ts "
                "ON audit_log(tenant_id, ts)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_log_action "
                "ON audit_log(action, ts)"
            )
            # --- v3 P1 named scopes, ACL and agent loadouts (idempotent) ---
            _v3_p1_cols = [
                ("visibility", "ALTER TABLE memory ADD COLUMN visibility TEXT NOT NULL DEFAULT 'team'"),
                ("owner_agent", "ALTER TABLE memory ADD COLUMN owner_agent TEXT NOT NULL DEFAULT ''"),
                ("team_id", "ALTER TABLE memory ADD COLUMN team_id TEXT NOT NULL DEFAULT ''"),
                ("acl_allowlist_json", "ALTER TABLE memory ADD COLUMN acl_allowlist_json TEXT NOT NULL DEFAULT '[]'"),
                ("layer", "ALTER TABLE memory ADD COLUMN layer TEXT NOT NULL DEFAULT 'L1'"),
            ]
            for _col, _ddl in _v3_p1_cols:
                if _col not in columns:
                    conn.execute(_ddl)
                    columns.add(_col)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scopes (
                    scope_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary TEXT DEFAULT '',
                    parent_scope_id TEXT DEFAULT '',
                    context_refs_json TEXT NOT NULL DEFAULT '[]',
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at REAL,
                    updated_at REAL
                );
                CREATE TABLE IF NOT EXISTS scope_bindings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    integration TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    created_at REAL,
                    UNIQUE(integration, kind, external_id)
                );
                CREATE TABLE IF NOT EXISTS agent_loadouts (
                    agent_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL DEFAULT 'reader',
                    scopes_json TEXT NOT NULL DEFAULT '[]',
                    max_layer TEXT NOT NULL DEFAULT 'L2',
                    max_items INTEGER NOT NULL DEFAULT 10,
                    max_chars INTEGER NOT NULL DEFAULT 4000,
                    read_only INTEGER NOT NULL DEFAULT 1,
                    can_propose INTEGER NOT NULL DEFAULT 1,
                    include_tags_json TEXT NOT NULL DEFAULT '[]',
                    exclude_tags_json TEXT NOT NULL DEFAULT '[]',
                    version INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_p1_acl
                    ON memory(tenant_id, visibility, owner_agent, team_id);
                CREATE INDEX IF NOT EXISTS idx_memory_p1_layer
                    ON memory(layer);
                CREATE INDEX IF NOT EXISTS idx_scope_bindings_scope
                    ON scope_bindings(scope_id);
                """
            )
            # Backfill existing rows safely (all idempotent).
            conn.execute(
                "UPDATE memory SET valid_from=COALESCE(valid_from, created_at) "
                "WHERE valid_from IS NULL"
            )
            conn.execute(
                "UPDATE memory SET archived=COALESCE(archived, 0) WHERE archived IS NULL"
            )
            conn.execute(
                "UPDATE memory SET access_count=COALESCE(access_count, 0) "
                "WHERE access_count IS NULL"
            )
            _hi_tags = (
                "lower(tags) LIKE '%architecture%' OR lower(tags) LIKE '%guardrail%' "
                "OR lower(tags) LIKE '%rule%' OR lower(tags) LIKE '%policy%' "
                "OR lower(tags) LIKE '%preference%' OR lower(tags) LIKE '%decision%' "
                "OR lower(tags) LIKE '%freeze%' OR lower(tags) LIKE '%safety%'"
            )
            if "importance" in _newly_added:
                conn.execute(
                    f"UPDATE memory SET importance=CASE WHEN {_hi_tags} "
                    "THEN 0.8 ELSE 0.5 END"
                )
            else:
                conn.execute(
                    f"UPDATE memory SET importance=CASE WHEN {_hi_tags} "
                    "THEN 0.8 ELSE 0.5 END WHERE importance IS NULL"
                )
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts "
                    "USING fts5(tokens, tokenize='unicode61')"
                )
                self._fts = True
            except sqlite3.OperationalError:
                self._fts = False
            self._init_kg_schema(conn)

    # ------------------------------------------------------------- helpers
    def _visible_sql(
        self, scope: str, tenant_id: str, project_id: str, agent_id: str,
        include_historical: bool = False,
    ) -> tuple[str, list[Any]]:
        scope = _valid_scope(scope)
        hist = "" if include_historical else " AND (m.valid_until IS NULL AND COALESCE(m.archived,0)=0)"
        if scope == "global":
            return (
                f"m.deleted=0 AND m.tenant_id=? AND m.scope='global'{hist}",
                [tenant_id],
            )
        if scope == "project":
            return (
                "m.deleted=0 AND m.tenant_id=? AND (m.scope='global' OR "
                f"(m.scope='project' AND m.project_id=?)){hist}",
                [tenant_id, project_id],
            )
        return (
            "m.deleted=0 AND m.tenant_id=? AND (m.scope='global' OR "
            "(m.scope='project' AND m.project_id=?) OR "
            f"(m.scope='agent' AND m.project_id=? AND m.agent_id=?)){hist}",
            [tenant_id, project_id, project_id, agent_id],
        )

    def _log_mutation_locked(
        self, *, action: str, record_id: str, old_id: str | None = None,
        actor: str = "", entity: str = "", attr: str = "",
        old_val: Any = None, new_val: Any = None, reason: str = "",
        source_ref: str = "", ts: float | None = None, tenant_id: str = "",
    ) -> None:
        """Append one mutation_log row. Caller must hold ``self._lock``.

        Intended to run inside an outer ``with self._conn:`` transaction so
        the log row commits atomically with the mutation it describes.
        """
        def _trunc(value: Any) -> str | None:
            if value is None:
                return None
            text = str(value)
            return text[:2000] if text else text

        self._conn.execute(
            "INSERT INTO mutation_log(ts, action, record_id, old_id, actor,"
            " entity, attr, old_val, new_val, reason, source_ref, tenant_id)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                float(ts if ts is not None else time.time()),
                str(action),
                str(record_id),
                (str(old_id) if old_id else None),
                (str(actor)[:200] if actor else ""),
                (str(entity or "")[:200]),
                (str(attr or "")[:200]),
                _trunc(old_val),
                _trunc(new_val),
                (str(reason or "")[:500]),
                (str(source_ref or "")[:500]),
                str(tenant_id or "")[:200],
            ),
        )

    def _log_audit_locked(
        self, *, tenant_id: str, actor: str, action: str, target: str,
        detail: dict[str, Any] | None = None, ts: float | None = None,
    ) -> None:
        """Append one audit_log row. Caller must hold ``self._lock``."""
        self._conn.execute(
            "INSERT INTO audit_log(ts, tenant_id, actor, action, target, detail_json)"
            " VALUES(?,?,?,?,?,?)",
            (
                float(ts if ts is not None else time.time()),
                str(tenant_id or "")[:200],
                str(actor or "")[:200],
                str(action or "")[:200],
                str(target or "")[:500],
                json.dumps(detail or {}, ensure_ascii=False)[:4000],
            ),
        )

    def _insert_evidence_locked(
        self, *, memory_id: str, memory_revision: int,
        refs: list[Any], now: float,
    ) -> int:
        """Insert memory_evidence rows for one memory revision."""
        rows = _evidence_rows_for(refs, now)
        for row in rows:
            self._conn.execute(
                "INSERT INTO memory_evidence(memory_id, memory_revision, source_type,"
                " source_id, source_revision, quote_or_locator, digest, created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (str(memory_id), int(memory_revision), *row),
            )
        return len(rows)

    @staticmethod
    def _row_to_item(
        row: sqlite3.Row, score: float | None = None,
        score_breakdown: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            evidence = json.loads(row["evidence_refs"] or "[]") if "evidence_refs" in row.keys() else []
            if not isinstance(evidence, list):
                evidence = []
        except (ValueError, TypeError):
            evidence = []
        try:
            allowlist = (
                json.loads(row["acl_allowlist_json"] or "[]")
                if "acl_allowlist_json" in row.keys() else []
            )
            if not isinstance(allowlist, list):
                allowlist = []
        except (ValueError, TypeError):
            allowlist = []
        item = {
            "id": row["id"],
            "text": row["text"],
            "scope": row["scope"],
            "tenant_id": row["tenant_id"],
            "project": row["project_id"],
            "agent": row["agent_id"],
            "user_id": row["user_id"],
            "tags": [t for t in (row["tags"] or "").split(",") if t],
            "meta": json.loads(row["meta_json"] or "{}"),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "has_embedding": bool(row["embedding"]),
            "dedupe_key": row["dedupe_key"] if "dedupe_key" in row.keys() else "",
            "valid_from": (float(row["valid_from"]) if "valid_from" in row.keys() and row["valid_from"] is not None else None),
            "valid_until": (float(row["valid_until"]) if "valid_until" in row.keys() and row["valid_until"] is not None else None),
            "supersedes_id": (row["supersedes_id"] if "supersedes_id" in row.keys() else None),
            "importance": (float(row["importance"]) if "importance" in row.keys() and row["importance"] is not None else 0.5),
            "access_count": (int(row["access_count"]) if "access_count" in row.keys() and row["access_count"] is not None else 0),
            "last_accessed_at": (float(row["last_accessed_at"]) if "last_accessed_at" in row.keys() and row["last_accessed_at"] is not None else None),
            "ttl_days": (float(row["ttl_days"]) if "ttl_days" in row.keys() and row["ttl_days"] is not None else None),
            "archived": (int(row["archived"]) if "archived" in row.keys() and row["archived"] is not None else 0),
            "entity": (str(row["entity"] or "") if "entity" in row.keys() else ""),
            "attr": (str(row["attr"] or "") if "attr" in row.keys() else ""),
            "val": (str(row["val"] or "") if "val" in row.keys() else ""),
            "source_ref": (str(row["source_ref"] or "") if "source_ref" in row.keys() else ""),
            "revision": (int(row["revision"]) if "revision" in row.keys() and row["revision"] is not None else 1),
            "evidence_refs": evidence,
            "visibility": (str(row["visibility"] or "team") if "visibility" in row.keys() else "team"),
            "owner_agent": (str(row["owner_agent"] or "") if "owner_agent" in row.keys() else ""),
            "team_id": (str(row["team_id"] or "") if "team_id" in row.keys() else ""),
            "acl_allowlist": allowlist,
            "layer": (str(row["layer"] or "L1") if "layer" in row.keys() else "L1"),
        }
        if score is not None:
            item["score"] = round(float(score), 6)
        if score_breakdown is not None:
            item["score_breakdown"] = {
                str(k): round(float(v), 4) for k, v in score_breakdown.items()
            }
        return item

    # ---------------------------------------------------------------- write
    def add(
        self,
        *,
        tenant_id: str,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "agent",
        text: str,
        user_id: str = "",
        tags: Any = None,
        meta: dict[str, Any] | None = None,
        embedding: Sequence[float] | None = None,
        related_to: Any = None,
        dedupe_key: str = "",
        dedupe: bool = False,
        importance: float | None = None,
        ttl_days: float | None = None,
        supersedes_id: str | None = None,
        entity: str = "",
        attr: str = "",
        val: str = "",
        source_ref: str = "",
        actor: str = "",
        evidence_refs: Any = None,
    ) -> str:
        """Insert a memory and return its id.

        ``dedupe`` defaults to False here to preserve append-only callers; the
        MCP/HTTP ``remember`` paths opt in to anti-rot upsert behaviour.
        """
        outcome = self.remember(
            tenant_id=tenant_id,
            project_id=project_id,
            agent_id=agent_id,
            scope=scope,
            text=text,
            user_id=user_id,
            tags=tags,
            meta=meta,
            embedding=embedding,
            related_to=related_to,
            dedupe_key=dedupe_key,
            dedupe=dedupe,
            importance=importance,
            ttl_days=ttl_days,
            supersedes_id=supersedes_id,
            entity=entity,
            attr=attr,
            val=val,
            source_ref=source_ref,
            actor=actor,
            evidence_refs=evidence_refs,
        )
        return outcome["id"]

    def remember(
        self,
        *,
        tenant_id: str,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "agent",
        text: str,
        user_id: str = "",
        tags: Any = None,
        meta: dict[str, Any] | None = None,
        embedding: Sequence[float] | None = None,
        related_to: Any = None,
        dedupe_key: str = "",
        dedupe: bool = True,
        importance: float | None = None,
        ttl_days: float | None = None,
        supersedes_id: str | None = None,
        entity: str = "",
        attr: str = "",
        val: str = "",
        source_ref: str = "",
        actor: str = "",
        evidence_refs: Any = None,
    ) -> dict[str, Any]:
        """Insert or upsert one memory, returning ``{id, action, ...}``.

        Dedupe order (same tenant/project/agent/scope only, active rows only):
          1. exact ``dedupe_key`` match;
          2. identical content hash;
          3. near-exact normalized content (whitespace/punctuation/tiny drift).
        An upsert refreshes text, tags, meta, embedding and timestamps in place
        so repeated writes never bloat the database.

        Bi-temporal (v2): when ``supersedes_id`` is given, or when
        ``scope=="global"`` and an active row shares the same ``dedupe_key``
        (even across project/agent), the old active row(s) are soft-superseded
        (``valid_until=now``, history preserved) and the new row links back via
        ``supersedes_id``.  Exact-duplicate text is a noop update (no new row),
        preserving the legacy anti-bloat behaviour asserted by existing tests.
        """
        content = str(text or "").strip()
        if not content:
            raise ValueError("text must not be empty")
        scope = _valid_scope(scope)
        key = str(dedupe_key or "").strip()[:200]
        now = time.time()
        tags_csv = _tags_csv(tags)
        tokens = tokenize_text(content + " " + tags_csv.replace(",", " "))
        vector = list(embedding or [])
        blob = pack_vector(vector) if vector else None
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]
        inferred_importance = _infer_importance(tags_csv)
        desired_importance: float | None = (
            _clamp_importance(importance, inferred_importance)
            if importance is not None else None
        )
        desired_ttl: float | None = None
        if ttl_days is not None:
            try:
                desired_ttl = float(ttl_days)
            except (TypeError, ValueError):
                desired_ttl = None
        explicit_id = str(supersedes_id or "").strip() or None
        entity_s = str(entity or "").strip()[:200]
        attr_s = str(attr or "").strip()[:200]
        val_s = str(val or "").strip()
        source_ref_s = str(source_ref or "").strip()[:500]
        actor_s = str(actor or user_id or agent_id or tenant_id)[:200]
        v3_refs: list[Any] | None = (
            _normalize_evidence_refs(evidence_refs) if evidence_refs is not None else None
        )

        def _final_meta(base: dict[str, Any] | None, src: str) -> dict[str, Any]:
            out: dict[str, Any] = dict(base or {}) if isinstance(base, dict) else {}
            if not src:
                out["orphan_source"] = True
            else:
                out.pop("orphan_source", None)
            return out

        def _row_old_val(r: Any) -> str:
            try:
                v = str(r["val"] or "") if "val" in r.keys() else ""
            except Exception:  # noqa: BLE001
                v = ""
            return v or str(r["text"] or "")

        with self._lock, self._conn:
            existing = (
                self._find_duplicate(
                    tenant_id=tenant_id,
                    project_id=project_id,
                    agent_id=agent_id,
                    scope=scope,
                    content=content,
                    digest=digest,
                    dedupe_key=key,
                )
                if dedupe
                else None
            )
            explicit_row = None
            if explicit_id:
                explicit_row = self._conn.execute(
                    "SELECT rowid, * FROM memory WHERE id=? AND tenant_id=? AND deleted=0",
                    (explicit_id, tenant_id),
                ).fetchone()
            exact_match = (
                existing is not None
                and _normalize_dedupe(existing["text"]) == _normalize_dedupe(content)
            )
            # --- v2.1 machine-native slot (entity, attr) targets ---
            # Active rows matching (tenant_id, scope, entity, attr) regardless
            # of project/agent. Changed val/text -> soft-supersede; unchanged
            # -> update the newest slot row in place (handled below).
            ea_rows: list[Any] = []
            ea_changed = False
            ea_extra: list[Any] = []
            if entity_s and attr_s:
                ea_rows = self._conn.execute(
                    "SELECT rowid, * FROM memory WHERE tenant_id=? AND scope=?"
                    " AND entity=? AND attr=? AND deleted=0 AND valid_until IS NULL"
                    " AND COALESCE(archived,0)=0 ORDER BY updated_at DESC",
                    (tenant_id, scope, entity_s, attr_s),
                ).fetchall()

                def _ea_row_changed(r: Any) -> bool:
                    if val_s:
                        old_v = str(r["val"] or "") if "val" in r.keys() else ""
                        return old_v != val_s
                    return _normalize_dedupe(str(r["text"] or "")) != _normalize_dedupe(content)

                ea_changed = any(_ea_row_changed(r) for r in ea_rows)
                if ea_rows and not ea_changed and existing is None:
                    existing = ea_rows[0]
                    exact_match = (
                        _normalize_dedupe(existing["text"]) == _normalize_dedupe(content)
                    )
                    ea_extra = list(ea_rows[1:])
            # --- bi-temporal supersede targets (active rows only) ---
            supersede_targets: list[Any] = []
            _seen_target_ids: set[str] = set()
            global_rows: list[Any] = []
            if dedupe and scope == "global" and key:
                global_rows = self._conn.execute(
                    "SELECT rowid, * FROM memory WHERE tenant_id=? AND scope='global' "
                    "AND dedupe_key=? AND deleted=0 AND valid_until IS NULL "
                    "AND COALESCE(archived,0)=0 ORDER BY updated_at DESC",
                    (tenant_id, key),
                ).fetchall()
            if not exact_match or ea_changed:
                if explicit_row is not None and explicit_row["valid_until"] is None and int(explicit_row["archived"] or 0) == 0:
                    supersede_targets.append(explicit_row)
                    _seen_target_ids.add(str(explicit_row["id"]))
                if ea_changed:
                    for _row in ea_rows:
                        if str(_row["id"]) not in _seen_target_ids:
                            supersede_targets.append(_row)
                            _seen_target_ids.add(str(_row["id"]))
                if not exact_match:
                    for _row in global_rows:
                        if str(_row["id"]) not in _seen_target_ids:
                            supersede_targets.append(_row)
                            _seen_target_ids.add(str(_row["id"]))
            supersedes_link: str | None = None
            if supersede_targets:
                supersedes_link = explicit_id or str(supersede_targets[0]["id"])
            elif exact_match:
                supersedes_link = None
            elif explicit_id:
                supersedes_link = explicit_id

            if existing is not None and not supersede_targets:
                rowid = int(existing["rowid"])
                record_id = existing["id"]
                old_norm = _normalize_dedupe(existing["text"])
                new_norm = _normalize_dedupe(content)
                if vector:
                    new_blob: bytes | None = pack_vector(vector)
                    new_dim = len(vector)
                elif new_norm == old_norm:
                    new_blob = existing["embedding"]
                    new_dim = int(existing["embedding_dim"] or 0)
                else:
                    new_blob = None
                    new_dim = 0
                stored_key = key or str(existing["dedupe_key"] or "")
                upd_importance = (
                    desired_importance if desired_importance is not None
                    else (float(existing["importance"]) if existing["importance"] is not None else inferred_importance)
                )
                upd_ttl = (
                    desired_ttl if ttl_days is not None
                    else (float(existing["ttl_days"]) if existing["ttl_days"] is not None else None)
                )
                prior_valid_from = (
                    float(existing["valid_from"]) if existing["valid_from"] is not None
                    else float(existing["created_at"])
                )
                _ex_entity = str(existing["entity"] or "") if "entity" in existing.keys() else ""
                _ex_attr = str(existing["attr"] or "") if "attr" in existing.keys() else ""
                _ex_val = str(existing["val"] or "") if "val" in existing.keys() else ""
                _ex_source = str(existing["source_ref"] or "") if "source_ref" in existing.keys() else ""
                stored_entity = entity_s or _ex_entity
                stored_attr = attr_s or _ex_attr
                stored_val = val_s if (entity_s or attr_s or val_s) else _ex_val
                stored_source = source_ref_s or _ex_source
                upd_meta = _final_meta(meta, stored_source)
                old_val_for_log = _row_old_val(existing)
                _ex_revision_raw = (
                    existing["revision"]
                    if "revision" in existing.keys() and existing["revision"] is not None
                    else 1
                )
                new_revision = int(_ex_revision_raw) + 1
                _ex_refs_json = (
                    existing["evidence_refs"]
                    if "evidence_refs" in existing.keys() and existing["evidence_refs"]
                    else "[]"
                )
                if v3_refs is not None:
                    upd_refs = list(v3_refs)
                    upd_refs_json = json.dumps(upd_refs, ensure_ascii=False)
                else:
                    upd_refs_json = _ex_refs_json
                    try:
                        _parsed_refs = json.loads(_ex_refs_json)
                        upd_refs = _parsed_refs if isinstance(_parsed_refs, list) else []
                    except (ValueError, TypeError):
                        upd_refs = []
                for _extra in ea_extra:
                    self._conn.execute(
                        "UPDATE memory SET valid_until=? WHERE id=? AND valid_until IS NULL",
                        (now, str(_extra["id"])),
                    )
                    self._log_mutation_locked(
                        action="supersede", record_id=str(_extra["id"]),
                        old_id=str(_extra["id"]), actor=actor_s,
                        entity=stored_entity, attr=stored_attr,
                        old_val=_row_old_val(_extra), new_val=stored_val or content,
                        reason=f"superseded_by:{record_id}",
                        source_ref=stored_source, ts=now, tenant_id=tenant_id,
                    )
                self._conn.execute(
                    "UPDATE memory SET text=?, tags=?, meta_json=?, embedding=?,"
                    " embedding_dim=?, hash=?, dedupe_key=?, created_at=?, updated_at=?,"
                    " importance=?, ttl_days=?, valid_from=?, valid_until=NULL, archived=0,"
                    " entity=?, attr=?, val=?, source_ref=?, revision=?, evidence_refs=?"
                    " WHERE rowid=?",
                    (
                        content,
                        tags_csv,
                        json.dumps(upd_meta, ensure_ascii=False),
                        new_blob,
                        new_dim,
                        digest,
                        stored_key,
                        now,
                        now,
                        upd_importance,
                        upd_ttl,
                        prior_valid_from,
                        stored_entity,
                        stored_attr,
                        stored_val,
                        stored_source,
                        new_revision,
                        upd_refs_json,
                        rowid,
                    ),
                )
                if v3_refs is not None:
                    self._insert_evidence_locked(
                        memory_id=str(record_id),
                        memory_revision=new_revision,
                        refs=v3_refs,
                        now=now,
                    )
                self._log_mutation_locked(
                    action="update", record_id=str(record_id), old_id=None,
                    actor=actor_s, entity=stored_entity, attr=stored_attr,
                    old_val=old_val_for_log, new_val=stored_val or content,
                    reason="remember_update", source_ref=stored_source, ts=now,
                    tenant_id=tenant_id,
                )
                self._log_audit_locked(
                    tenant_id=tenant_id, actor=actor_s, action="remember_update",
                    target=str(record_id),
                    detail={
                        "action": "updated", "scope": scope,
                        "revision": new_revision,
                    },
                    ts=now,
                )
                if self._fts:
                    self._conn.execute("DELETE FROM memory_fts WHERE rowid=?", (rowid,))
                    if tokens:
                        self._conn.execute(
                            "INSERT INTO memory_fts(rowid, tokens) VALUES(?,?)",
                            (rowid, tokens),
                        )
                self._link_related(tenant_id, project_id, record_id, related_to, now)
                return {
                    "id": record_id,
                    "action": "updated",
                    "scope": scope,
                    "dedupe_key": stored_key,
                    "embedded": bool(new_dim),
                    "supersedes_id": None,
                    "superseded_id": None,
                    "importance": upd_importance,
                    "ttl_days": upd_ttl,
                    "entity": stored_entity,
                    "attr": stored_attr,
                    "val": stored_val,
                    "source_ref": stored_source,
                    "orphan_source": bool(upd_meta.get("orphan_source")),
                    "revision": new_revision,
                    "evidence_refs": upd_refs,
                }

            # Insert path (possibly superseding one or more active rows).
            for _target in supersede_targets:
                self._conn.execute(
                    "UPDATE memory SET valid_until=? WHERE id=? AND valid_until IS NULL",
                    (now, str(_target["id"])),
                )
            ins_importance = (
                desired_importance if desired_importance is not None else inferred_importance
            )
            ins_meta = _final_meta(meta, source_ref_s)
            record_id = uuid.uuid4().hex
            ins_refs = list(v3_refs or [])
            ins_refs_json = json.dumps(ins_refs, ensure_ascii=False)
            cursor = self._conn.execute(
                "INSERT INTO memory(id, tenant_id, project_id, agent_id, scope, user_id,"
                " text, tags, meta_json, embedding, embedding_dim, hash, dedupe_key,"
                " created_at, updated_at, deleted, valid_from, valid_until, supersedes_id,"
                " importance, access_count, last_accessed_at, ttl_days, archived,"
                " entity, attr, val, source_ref, revision, evidence_refs)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,0,NULL,?,0,?,?,?,?,?,?)",
                (
                    record_id,
                    tenant_id,
                    project_id,
                    agent_id,
                    scope,
                    user_id,
                    content,
                    tags_csv,
                    json.dumps(ins_meta, ensure_ascii=False),
                    blob,
                    len(vector),
                    digest,
                    key,
                    now,
                    now,
                    now,
                    None,
                    supersedes_link,
                    ins_importance,
                    desired_ttl,
                    entity_s,
                    attr_s,
                    val_s,
                    source_ref_s,
                    1,
                    ins_refs_json,
                ),
            )
            rowid = cursor.lastrowid
            if ins_refs:
                self._insert_evidence_locked(
                    memory_id=str(record_id), memory_revision=1,
                    refs=ins_refs, now=now,
                )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor_s, action="remember_insert",
                target=str(record_id),
                detail={
                    "action": "inserted", "scope": scope, "revision": 1,
                    "evidence_count": len(ins_refs),
                },
                ts=now,
            )
            if self._fts and tokens:
                self._conn.execute(
                    "INSERT INTO memory_fts(rowid, tokens) VALUES(?,?)", (rowid, tokens)
                )
            self._link_related(tenant_id, project_id, record_id, related_to, now)
            for _target in supersede_targets:
                self._log_mutation_locked(
                    action="supersede", record_id=str(_target["id"]),
                    old_id=str(_target["id"]), actor=actor_s,
                    entity=entity_s, attr=attr_s,
                    old_val=_row_old_val(_target), new_val=val_s or content,
                    reason=f"superseded_by:{record_id}",
                    source_ref=source_ref_s, ts=now, tenant_id=tenant_id,
                )
            self._log_mutation_locked(
                action="insert", record_id=str(record_id),
                old_id=supersedes_link, actor=actor_s,
                entity=entity_s, attr=attr_s, old_val=None,
                new_val=val_s or content, reason="remember_insert",
                source_ref=source_ref_s, ts=now, tenant_id=tenant_id,
            )
        return {
            "id": record_id,
            "action": "inserted",
            "scope": scope,
            "dedupe_key": key,
            "embedded": bool(vector),
            "supersedes_id": supersedes_link,
            "superseded_id": supersedes_link,
            "superseded_ids": [str(t["id"]) for t in supersede_targets],
            "importance": ins_importance,
            "ttl_days": desired_ttl,
            "entity": entity_s,
            "attr": attr_s,
            "val": val_s,
            "source_ref": source_ref_s,
            "orphan_source": bool(ins_meta.get("orphan_source")),
            "revision": 1,
            "evidence_refs": ins_refs,
        }

    def _find_duplicate(
        self,
        *,
        tenant_id: str,
        project_id: str,
        agent_id: str,
        scope: str,
        content: str,
        digest: str,
        dedupe_key: str,
    ) -> sqlite3.Row | None:
        """Return the newest matching active row in the same partition, if any."""
        where = (
            "tenant_id=? AND project_id=? AND agent_id=? AND scope=? AND deleted=0 "
            "AND valid_until IS NULL AND COALESCE(archived,0)=0"
        )
        params: list[Any] = [tenant_id, project_id, agent_id, scope]
        if dedupe_key:
            row = self._conn.execute(
                f"SELECT rowid, * FROM memory WHERE {where} AND dedupe_key=?"
                " ORDER BY updated_at DESC LIMIT 1",
                [*params, dedupe_key],
            ).fetchone()
            if row is not None:
                return row
        row = self._conn.execute(
            f"SELECT rowid, * FROM memory WHERE {where} AND hash=?"
            " ORDER BY updated_at DESC LIMIT 1",
            [*params, digest],
        ).fetchone()
        if row is not None:
            return row
        target = _normalize_dedupe(content)
        if len(target) < 6:
            return None
        candidates = self._conn.execute(
            f"SELECT rowid, * FROM memory WHERE {where}"
            " ORDER BY updated_at DESC LIMIT 200",
            params,
        ).fetchall()
        for candidate in candidates:
            if _near_exact(target, _normalize_dedupe(candidate["text"])):
                return candidate
        return None

    def _link_related(
        self,
        tenant_id: str,
        project_id: str,
        record_id: str,
        related_to: Any,
        now: float,
    ) -> None:
        for dst in self._related_ids(related_to):
            if not dst or dst == record_id:
                continue
            exists = self._conn.execute(
                "SELECT 1 FROM kg_edges WHERE tenant_id=? AND project_id=? AND"
                " src_id=? AND dst_id=? LIMIT 1",
                (tenant_id, project_id, record_id, dst),
            ).fetchone()
            if exists:
                continue
            self._add_edge(tenant_id, project_id, record_id, dst, "related", 1.0, now)
            self._add_edge(tenant_id, project_id, dst, record_id, "related", 1.0, now)

    @staticmethod
    def _related_ids(value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            parts = re.split(r"[,，\s]+", value)
        else:
            parts = [str(v) for v in value]
        out: list[str] = []
        for part in parts:
            item = part.strip()
            if item and item not in out:
                out.append(item)
        return out[:20]

    def _add_edge(
        self,
        tenant_id: str,
        project_id: str,
        src: str,
        dst: str,
        relation: str,
        weight: float,
        now: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO kg_edges(tenant_id, project_id, src_id, dst_id, relation, weight,"
            " created_at) VALUES(?,?,?,?,?,?,?)",
            (tenant_id, project_id, src, dst, relation, float(weight), now),
        )

    # ----------------------------------------------------------------- read
    def get(self, record_id: str, *, tenant_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if tenant_id:
                row = self._conn.execute(
                    "SELECT * FROM memory WHERE id=? AND tenant_id=? AND deleted=0",
                    (record_id, tenant_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM memory WHERE id=? AND deleted=0", (record_id,)
                ).fetchone()
        return self._row_to_item(row) if row else None

    # ------------------------------------------------------------- v3 P1 ACL
    @staticmethod
    def _policy_from_row(row: sqlite3.Row | None, agent_id: str) -> dict[str, Any]:
        if row is None:
            return {
                "agent_id": str(agent_id or ""), "known": False,
                "role": "reader", "scopes": [], "max_layer": "L1",
                "max_items": 10, "max_chars": 4000,
                "read_only": True, "can_propose": False,
                "include_tags": [], "exclude_tags": [],
                "version": 0, "updated_at": None,
            }
        def safe_list(raw: Any) -> list[str]:
            try:
                return _json_list(raw, field="loadout list", strings=True)
            except ValueError:
                return []
        try:
            max_layer = _valid_layer(row["max_layer"])
        except ValueError:
            max_layer = "L1"
        return {
            "agent_id": str(row["agent_id"]), "known": True,
            "role": str(row["role"] or "reader"),
            "scopes": safe_list(row["scopes_json"]),
            "max_layer": max_layer,
            "max_items": max(1, min(int(row["max_items"] or 10), 100)),
            "max_chars": max(1, min(int(row["max_chars"] or 4000), 1000000)),
            "read_only": bool(row["read_only"]),
            "can_propose": bool(row["can_propose"]),
            "include_tags": safe_list(row["include_tags_json"]),
            "exclude_tags": safe_list(row["exclude_tags_json"]),
            "version": int(row["version"] or 1),
            "updated_at": (float(row["updated_at"]) if row["updated_at"] is not None else None),
        }

    def agent_policy(self, agent_id: str) -> dict[str, Any]:
        """Return the stored loadout or a fail-closed unknown-agent policy."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_loadouts WHERE agent_id=?", (str(agent_id or ""),)
            ).fetchone()
        return self._policy_from_row(row, str(agent_id or ""))

    def agent_can_write(self, agent_id: str) -> bool:
        if self.acl_mode != "enforce":
            return True
        policy = self.agent_policy(agent_id)
        return bool(policy["known"] and not policy["read_only"])

    def agent_can_propose(self, agent_id: str) -> bool:
        if self.acl_mode != "enforce":
            return True
        policy = self.agent_policy(agent_id)
        return bool(policy["known"] and policy["can_propose"])

    @staticmethod
    def _acl_predicate(policy: dict[str, Any], team_id: str) -> tuple[str, list[Any]]:
        """Build the SQL-only authorization predicate applied before ranking."""
        params: list[Any] = []
        scopes = list(dict.fromkeys(["global", *policy.get("scopes", [])]))
        wildcard = "*" in scopes
        if wildcard:
            scope_sql = "1=1"
        else:
            placeholders = ",".join("?" for _ in scopes)
            scope_sql = f"m.scope IN ({placeholders})"
            params.extend(scopes)
            if "agent" in scopes:
                scope_sql += " AND (m.scope<>'agent' OR m.agent_id=?)"
                params.append(str(policy["agent_id"]))

        visibility = "lower(COALESCE(NULLIF(m.visibility,''),'team'))"
        if not policy.get("known"):
            # Unknown agents receive untagged team/global data only: never private
            # or restricted rows, even if their identifier appears in JSON text.
            visibility_sql = f"({visibility}='team' AND COALESCE(m.team_id,'')='')"
        else:
            agent = str(policy["agent_id"])
            visibility_sql = (
                f"(({visibility}='team' AND (COALESCE(m.team_id,'')='' "
                "OR COALESCE(m.team_id,'')=?)) "
                f"OR ({visibility}='private' AND COALESCE(m.owner_agent,'')=?) "
                f"OR ({visibility}='restricted' AND (COALESCE(m.owner_agent,'')=? "
                "OR CASE WHEN json_valid(COALESCE(m.acl_allowlist_json,'[]')) "
                "THEN EXISTS(SELECT 1 FROM json_each(m.acl_allowlist_json) "
                "WHERE CAST(value AS TEXT)=?) ELSE 0 END)))"
            )
            params.extend([str(team_id or ""), agent, agent, agent])

        max_layer = {"L1": 1, "L2": 2, "L3": 3}[str(policy.get("max_layer") or "L1")]
        layer_sql = (
            "CASE upper(COALESCE(NULLIF(m.layer,''),'L1')) "
            "WHEN 'L1' THEN 1 WHEN 'L2' THEN 2 WHEN 'L3' THEN 3 ELSE 99 END <= ?"
        )
        params.append(max_layer)

        include_json = json.dumps(policy.get("include_tags", []), ensure_ascii=False)
        exclude_json = json.dumps(policy.get("exclude_tags", []), ensure_ascii=False)
        tag_sql = (
            "(json_array_length(?)=0 OR EXISTS(SELECT 1 FROM json_each(?) "
            "WHERE INSTR(','||COALESCE(m.tags,'')||',', ','||CAST(value AS TEXT)||',')>0)) "
            "AND NOT EXISTS(SELECT 1 FROM json_each(?) "
            "WHERE INSTR(','||COALESCE(m.tags,'')||',', ','||CAST(value AS TEXT)||',')>0)"
        )
        params.extend([include_json, include_json, exclude_json])
        return f"({scope_sql}) AND {visibility_sql} AND {layer_sql} AND {tag_sql}", params

    def _acl_denied_count_locked(
        self, base_where: str, base_params: list[Any], acl_sql: str, acl_params: list[Any],
    ) -> int:
        return int(self._conn.execute(
            f"SELECT COUNT(1) FROM memory m WHERE ({base_where}) AND NOT ({acl_sql})",
            [*base_params, *acl_params],
        ).fetchone()[0])

    def update_memory_acl(
        self, record_id: str, *, tenant_id: str, visibility: str = "team",
        owner_agent: str = "", team_id: str = "", acl_allowlist: Any = None,
        layer: str = "L1", actor: str = "",
    ) -> dict[str, Any] | None:
        """Set P1 access metadata without changing text, ranking or revision."""
        visibility_s = str(visibility or "team").strip().lower()
        if visibility_s not in {"private", "team", "restricted"}:
            raise ValueError("visibility must be private, team or restricted")
        try:
            layer_s = _valid_layer(layer)
        except ValueError as exc:
            raise ValueError("layer must be L1, L2 or L3") from exc
        allow = _json_list(acl_allowlist, field="acl_allowlist", strings=True)
        now = time.time()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM memory WHERE id=? AND tenant_id=? AND deleted=0",
                (record_id, tenant_id),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE memory SET visibility=?, owner_agent=?, team_id=?,"
                " acl_allowlist_json=?, layer=? WHERE id=?",
                (visibility_s, str(owner_agent or "")[:200], str(team_id or "")[:200],
                 json.dumps(allow, ensure_ascii=False), layer_s, record_id),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=str(actor or "")[:200],
                action="update_memory_acl", target=record_id,
                detail={"visibility": visibility_s, "team_id": str(team_id or ""),
                        "layer": layer_s, "allowlist_count": len(allow)}, ts=now,
            )
            updated = self._conn.execute(
                "SELECT * FROM memory WHERE id=?", (record_id,)
            ).fetchone()
        return self._row_to_item(updated)

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Backward-compatible hit-list facade over :meth:`search_detailed`."""
        return self.search_detailed(**kwargs)["hits"]

    def search_detailed(
        self,
        *,
        tenant_id: str,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "agent",
        query: str = "",
        limit: int = 6,
        query_vector: Sequence[float] | None = None,
        half_life_days: float | None = None,
        include_historical: bool = False,
        max_items: int | None = None,
        max_chars: int | None = None,
        team_id: str = "",
        acl_agent_id: str | None = None,
        mutate: bool = True,
    ) -> dict[str, Any]:
        requested_limit = max(1, min(int(limit or 6), 100))
        limit = requested_limit
        acl_agent = str(agent_id if acl_agent_id is None else acl_agent_id)
        policy = self.agent_policy(acl_agent)
        use_policy_budget = self.acl_mode != "off" and (
            bool(policy["known"]) or self.acl_mode == "enforce"
        )
        effective_items = requested_limit
        item_source = "request"
        if max_items is not None:
            effective_items = min(
                effective_items, _bounded_int(max_items, field="max_items", low=1, high=100)
            )
        effective_chars: int | None = None
        char_source = "none"
        if max_chars is not None:
            effective_chars = _bounded_int(
                max_chars, field="max_chars", low=1, high=1000000
            )
            char_source = "request"
        if use_policy_budget:
            if int(policy["max_items"]) < effective_items:
                effective_items = int(policy["max_items"])
                item_source = "loadout"
            if effective_chars is None or int(policy["max_chars"]) < effective_chars:
                effective_chars = int(policy["max_chars"])
                char_source = "loadout"

        base_where, base_params = self._visible_sql(
            scope, tenant_id, project_id, agent_id,
            include_historical=include_historical,
        )
        where = base_where
        params = list(base_params)
        acl_sql = ""
        acl_params: list[Any] = []
        acl_denied = 0
        if self.acl_mode != "off":
            acl_sql, acl_params = self._acl_predicate(policy, team_id)
            with self._lock:
                acl_denied = self._acl_denied_count_locked(
                    base_where, base_params, acl_sql, acl_params
                )
            if self.acl_mode == "enforce":
                # Authorization is part of every candidate query, before FTS/LIKE
                # ranking and LIMIT; no unauthorized row is fetched for post-filtering.
                where = f"({base_where}) AND ({acl_sql})"
                params = [*base_params, *acl_params]
        text = str(query or "").strip()
        query_vector = list(query_vector or [])
        has_vec = bool(query_vector)
        rows: list[sqlite3.Row] = []
        lexical: dict[str, float] = {}
        vector_fallback = False

        with self._lock:
            if text and self._fts:
                expr = match_expr(text)
                if expr:
                    try:
                        raw = self._conn.execute(
                            "SELECT m.*, bm25(memory_fts) AS rank FROM memory_fts f "
                            "JOIN memory m ON m.rowid=f.rowid "
                            f"WHERE memory_fts MATCH ? AND {where} "
                            "ORDER BY rank LIMIT ?",
                            [expr, *params, limit * 8],
                        ).fetchall()
                    except sqlite3.OperationalError:
                        raw = []
                    if raw:
                        rows = raw
                        for r in raw:
                            lexical[r["id"]] = lex_absolute_scale(float(r["rank"]))
            if not rows and text:
                like = f"%{text}%"
                rows = self._conn.execute(
                    f"SELECT m.* FROM memory m WHERE {where} AND (m.text LIKE ? OR m.tags LIKE ?) "
                    "ORDER BY created_at DESC LIMIT ?",
                    [*params, like, like, limit * 8],
                ).fetchall()
            if not rows and text and has_vec:
                vector_fallback = True
                try:
                    bounded = max(32, min(limit * 16, 400))
                    candidates = self._conn.execute(
                        f"SELECT m.* FROM memory m WHERE {where} "
                        "AND m.embedding IS NOT NULL "
                        "AND COALESCE(m.embedding_dim,0) > 0 "
                        "ORDER BY m.updated_at DESC LIMIT ?",
                        [*params, bounded],
                    ).fetchall()
                    ranked_rows: list[tuple[float, sqlite3.Row]] = []
                    for candidate in candidates:
                        try:
                            sim = cosine(
                                query_vector, unpack_vector(candidate["embedding"])
                            )
                        except (TypeError, ValueError, OverflowError):
                            sim = 0.0
                        if sim > 0.0:
                            ranked_rows.append((sim, candidate))
                    ranked_rows.sort(key=lambda pair: pair[0], reverse=True)
                    rows = [row for _sim, row in ranked_rows[: max(limit * 8, limit)]]
                except Exception as exc:  # noqa: BLE001 - semantic fallback is fail-open
                    rows = []
                    logger.debug("vector fallback failed (fail-open): %s", exc)
            if not rows and not text:
                rows = self._conn.execute(
                    f"SELECT m.* FROM memory m WHERE {where} ORDER BY m.created_at DESC LIMIT ?",
                    [*params, limit * 8],
                ).fetchall()

        half_life = float(
            self.half_life_days if half_life_days is None else half_life_days
        ) or 30.0
        now = time.time()
        scored: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            importance_val = _clamp_importance(
                row["importance"] if "importance" in row.keys() else 0.5, 0.5
            )
            access_val = 0
            try:
                access_val = int(row["access_count"] or 0) if "access_count" in row.keys() else 0
            except (TypeError, ValueError):
                access_val = 0
            access_bonus = min(0.10, 0.02 * math.log1p(max(0, access_val)))
            if row["id"] in lexical:
                lex = lexical[row["id"]]
            elif vector_fallback:
                lex = 0.0
            else:
                lex = (1.0 / (1.0 + index)) if text else 0.0
            decay = _decay_value(
                created_at=float(row["created_at"]),
                last_accessed_at=(row["last_accessed_at"] if "last_accessed_at" in row.keys() else None),
                importance=importance_val,
                half_life_days=half_life,
                now=now,
            )
            vec = 0.0
            if has_vec and row["embedding"]:
                vec = max(0.0, cosine(query_vector, unpack_vector(row["embedding"])))
            if not text:
                score = 0.65 * decay + 0.35 * importance_val + access_bonus
            elif has_vec:
                score = (
                    0.30 * lex + 0.35 * vec + 0.20 * decay
                    + 0.15 * importance_val + access_bonus
                )
            else:
                # Re-normalize the embedding-enabled weights (excluding vec)
                # cleanly: (0.30+0.20+0.15)=0.65.
                score = (0.30 * lex + 0.20 * decay + 0.15 * importance_val) / 0.65 + access_bonus
            score = max(0.0, min(1.0, float(score)))
            scored.append({
                "row": row, "score": score, "decay": decay,
                "lex": float(lex), "cos": float(vec),
                "importance_val": float(importance_val),
                "access_boost": float(access_bonus), "kg_boost": 0.0,
            })

        self._apply_kg_boost(scored, tenant_id, project_id)
        scored.sort(key=lambda item: (item["score"], float(item["row"]["created_at"])), reverse=True)
        top = scored[:effective_items]
        item_truncated = len(scored) - len(top)
        budgeted: list[dict[str, Any]] = []
        used_chars = 0
        char_truncated = 0
        for candidate in top:
            text_chars = len(str(candidate["row"]["text"] or ""))
            if effective_chars is not None and used_chars + text_chars > effective_chars:
                char_truncated = len(top) - len(budgeted)
                break
            budgeted.append(candidate)
            used_chars += text_chars
        top = budgeted

        # Access reinforcement: bump returned hits (non-fatal if busy).
        bumped: set[str] = set()
        if mutate:
            try:
                with self._lock, self._conn:
                    for item in top:
                        rid = str(item["row"]["id"])
                        cur = self._conn.execute(
                            "UPDATE memory SET access_count=COALESCE(access_count,0)+1, "
                            "last_accessed_at=? WHERE id=? AND tenant_id=?",
                            (now, rid, tenant_id),
                        )
                        if cur.rowcount:
                            bumped.add(rid)
            except sqlite3.Error:
                bumped = set()

        out: list[dict[str, Any]] = []
        for item in top:
            breakdown = {
                "lex": round(float(item.get("lex", 0.0)), 4),
                "cos": round(float(item.get("cos", 0.0)), 4),
                "decay": round(float(item.get("decay", 0.0)), 4),
                "importance": round(float(item.get("importance_val", 0.0)), 4),
                "access_boost": round(float(item.get("access_boost", 0.0)), 4),
                "kg_boost": round(float(item.get("kg_boost", 0.0)), 4),
            }
            built = self._row_to_item(item["row"], item["score"], breakdown)
            if built["id"] in bumped:
                built["access_count"] = int(built.get("access_count") or 0) + 1
                built["last_accessed_at"] = float(now)
            out.append(built)

        filtered_out = self.filtered_out_counts(
            tenant_id=tenant_id, project_id=project_id, agent_id=agent_id,
            scope=scope, include_historical=include_historical,
        )
        if self.acl_mode == "enforce":
            filtered_out["acl"] = acl_denied
        elif self.acl_mode == "shadow":
            filtered_out["shadow_acl"] = acl_denied
        filtered_out["budget_items"] = item_truncated
        filtered_out["budget_chars"] = char_truncated
        budget = {
            "requested_items": requested_limit,
            "requested_max_items": max_items,
            "requested_max_chars": max_chars,
            "max_items": effective_items,
            "max_chars": effective_chars,
            "used_items": len(out),
            "used_chars": used_chars,
            "truncated_items": item_truncated,
            "truncated_chars": char_truncated,
            "item_source": item_source,
            "char_source": char_source,
        }
        acl = {
            "mode": self.acl_mode,
            "agent_id": acl_agent,
            "known_agent": bool(policy["known"]),
            "read_only": bool(policy["read_only"]),
            "can_propose": bool(policy["can_propose"]),
            "max_layer": policy["max_layer"],
            "scopes": (["*"] if "*" in policy["scopes"] else list(dict.fromkeys(["global", *policy["scopes"]]))),
            "filtered": acl_denied if self.acl_mode == "enforce" else 0,
            "would_filter": acl_denied if self.acl_mode == "shadow" else 0,
        }
        if mutate and self.acl_mode == "shadow" and acl_denied:
            # Shadow observations are best-effort and must never block recall.
            try:
                with self._lock, self._conn:
                    self._log_audit_locked(
                        tenant_id=tenant_id, actor=acl_agent,
                        action="acl_shadow_recall", target=acl_agent,
                        detail={
                            "would_filter": acl_denied, "returned": len(out),
                            "known_agent": bool(policy["known"]),
                            "budget_items": item_truncated,
                            "budget_chars": char_truncated,
                        }, ts=now,
                    )
            except sqlite3.Error:
                pass
        return {"hits": out, "filtered_out": filtered_out, "budget": budget,
                "acl": acl, "vector_fallback": bool(vector_fallback)}

    def recall(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Alias for :meth:`search` (MCP ``recall`` terminology)."""
        return self.search(**kwargs)

    def filtered_out_counts(
        self, *, tenant_id: str, project_id: str = "", agent_id: str = "",
        scope: str = "agent", include_historical: bool = False,
    ) -> dict[str, int]:
        """Transparent counts of partition-visible rows hidden by default.

        Disjoint categories: ``superseded_or_expired`` = ``valid_until`` set;
        ``archived`` = still time-valid but ``archived=1``.  With
        ``include_historical=True`` nothing is filtered, so both are 0.
        """
        if include_historical:
            return {"superseded_or_expired": 0, "archived": 0}
        where, params = self._visible_sql(
            scope, tenant_id, project_id, agent_id, include_historical=True,
        )
        with self._lock:
            sup = int(self._conn.execute(
                f"SELECT COUNT(1) FROM memory m WHERE {where} AND m.valid_until IS NOT NULL",
                params,
            ).fetchone()[0])
            arc = int(self._conn.execute(
                f"SELECT COUNT(1) FROM memory m WHERE {where} AND m.valid_until IS NULL"
                " AND COALESCE(m.archived,0)=1",
                params,
            ).fetchone()[0])
        return {"superseded_or_expired": sup, "archived": arc}

    def recall_with_explanation(self, **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Legacy tuple facade with additive non-zero P1 filter counts."""
        detailed = self.search_detailed(**kwargs)
        filtered = dict(detailed["filtered_out"])
        for key in ("acl", "shadow_acl", "budget_items", "budget_chars"):
            if not filtered.get(key):
                filtered.pop(key, None)
        return detailed["hits"], filtered

    # ------------------------------------------------------- v2.1 glass-box
    def list_mutations(
        self, *, limit: int = 50, since_ts: float | None = None,
        action: str | None = None, tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Newest-first mutation read, optionally isolated to one tenant."""
        limit = max(1, min(int(limit or 50), 500))
        conds: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            conds.append("tenant_id = ?")
            params.append(str(tenant_id))
        if since_ts is not None:
            conds.append("ts >= ?")
            params.append(float(since_ts))
        if action:
            conds.append("action = ?")
            params.append(str(action))
        where = (" WHERE " + " AND ".join(conds)) if conds else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM mutation_log{where} ORDER BY id DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "id": int(r["id"]), "ts": float(r["ts"]),
                "action": r["action"], "record_id": r["record_id"],
                "old_id": r["old_id"], "actor": r["actor"] or "",
                "entity": r["entity"] or "", "attr": r["attr"] or "",
                "old_val": r["old_val"], "new_val": r["new_val"],
                "reason": r["reason"] or "", "source_ref": r["source_ref"] or "",
                "tenant_id": r["tenant_id"] or "",
            })
        return out

    def active_structured_facts(
        self, tenant_id: str | None = None, *, limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Active rows carrying a machine-native (entity, attr) slot."""
        limit = max(1, min(int(limit or 500), 2000))
        conds = [
            "deleted=0", "valid_until IS NULL", "COALESCE(archived,0)=0",
            "COALESCE(entity,'')<>''", "COALESCE(attr,'')<>''",
        ]
        params: list[Any] = []
        if tenant_id:
            conds.append("tenant_id=?")
            params.append(tenant_id)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memory WHERE {' AND '.join(conds)}"
                " ORDER BY entity, attr, updated_at DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def orphan_source_count(self, tenant_id: str | None = None) -> int:
        """Active rows with no ``source_ref`` (canonical orphan definition)."""
        conds = [
            "deleted=0", "valid_until IS NULL", "COALESCE(archived,0)=0",
            "COALESCE(source_ref,'')=''",
        ]
        params: list[Any] = []
        if tenant_id:
            conds.append("tenant_id=?")
            params.append(tenant_id)
        with self._lock:
            return int(self._conn.execute(
                f"SELECT COUNT(1) FROM memory WHERE {' AND '.join(conds)}", params,
            ).fetchone()[0])

    def update_structured_fields(
        self, record_id: str, *, tenant_id: str | None = None,
        entity: str = "", attr: str = "", val: str = "", source_ref: str = "",
        actor: str = "", reason: str = "structured_update",
    ) -> dict[str, Any] | None:
        """Cleanly set (entity, attr, val, source_ref) on an existing row.

        Preserves text/id/history; refreshes ``meta.orphan_source`` and
        appends a ``mutation_log`` ``update`` row. Returns the updated item
        or ``None`` when the row does not exist.
        """
        entity_s = str(entity or "").strip()[:200]
        attr_s = str(attr or "").strip()[:200]
        val_s = str(val or "").strip()
        source_ref_s = str(source_ref or "").strip()[:500]
        now = time.time()
        with self._lock, self._conn:
            if tenant_id:
                row = self._conn.execute(
                    "SELECT * FROM memory WHERE id=? AND tenant_id=? AND deleted=0",
                    (record_id, tenant_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM memory WHERE id=? AND deleted=0", (record_id,),
                ).fetchone()
            if row is None:
                return None
            old_val = (str(row["val"] or "") if "val" in row.keys() else "") or str(row["text"] or "")
            try:
                meta_d: dict[str, Any] = json.loads(row["meta_json"] or "{}")
                if not isinstance(meta_d, dict):
                    meta_d = {}
            except (ValueError, TypeError):
                meta_d = {}
            if not source_ref_s:
                meta_d["orphan_source"] = True
            else:
                meta_d.pop("orphan_source", None)
            self._conn.execute(
                "UPDATE memory SET entity=?, attr=?, val=?, source_ref=?,"
                " meta_json=?, updated_at=?, revision=COALESCE(revision,1)+1"
                " WHERE id=?",
                (entity_s, attr_s, val_s, source_ref_s,
                 json.dumps(meta_d, ensure_ascii=False), now, record_id),
            )
            mutation_tenant = str(tenant_id or row["tenant_id"] or "")
            self._log_mutation_locked(
                action="update", record_id=str(record_id), old_id=None,
                actor=str(actor or "")[:200], entity=entity_s, attr=attr_s,
                old_val=old_val, new_val=val_s or str(row["text"] or ""),
                reason=reason, source_ref=source_ref_s, ts=now,
                tenant_id=mutation_tenant,
            )
            self._log_audit_locked(
                tenant_id=str(tenant_id or row["tenant_id"] or ""),
                actor=str(actor or "")[:200], action="update_structured_fields",
                target=str(record_id),
                detail={"reason": reason, "entity": entity_s, "attr": attr_s},
                ts=now,
            )
            updated = self._conn.execute(
                "SELECT * FROM memory WHERE id=?", (record_id,),
            ).fetchone()
        return self._row_to_item(updated) if updated else None

    def _apply_kg_boost(
        self, scored: list[dict[str, Any]], tenant_id: str, project_id: str
    ) -> None:
        """Boost candidates that are 1 hop away from a strong candidate."""
        if len(scored) < 2:
            return
        by_id = {item["row"]["id"]: item for item in scored}
        seeds = [item["row"]["id"] for item in scored[: min(5, len(scored))]]
        if not seeds:
            return
        placeholders = ",".join("?" for _ in seeds)
        with self._lock:
            edges = self._conn.execute(
                "SELECT src_id, dst_id, weight FROM kg_edges "
                f"WHERE tenant_id=? AND project_id=? AND valid_until IS NULL "
                f"AND (src_id IN ({placeholders}) OR dst_id IN ({placeholders})) LIMIT 200",
                [tenant_id, project_id, *seeds, *seeds],
            ).fetchall()
        neighbors: dict[str, float] = {}
        seed_set = set(seeds)
        for edge in edges:
            weight = float(edge["weight"] or 1.0)
            for src, dst in ((edge["src_id"], edge["dst_id"]), (edge["dst_id"], edge["src_id"])):
                if src in seed_set and dst in by_id and dst not in seed_set:
                    neighbors[dst] = max(neighbors.get(dst, 0.0), weight)
        for record_id, weight in neighbors.items():
            item = by_id[record_id]
            before = float(item["score"])
            item["score"] = min(1.0, item["score"] + 0.08 * max(0.0, min(weight, 2.0)))
            item["kg_boost"] = float(item["score"]) - before

    def list_memories(
        self,
        *,
        tenant_id: str,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "agent",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
        since: float | None = None,
        include_historical: bool = False,
        team_id: str = "",
        acl_agent_id: str | None = None,
        all_scopes: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        limit = max(1, min(int(limit or 50), 500))
        offset = max(0, int(offset or 0))
        if all_scopes:
            hist = "" if include_historical else " AND (m.valid_until IS NULL AND COALESCE(m.archived,0)=0)"
            where = f"m.deleted=0 AND m.tenant_id=?{hist}"
            params: list[Any] = [tenant_id]
        else:
            where, params = self._visible_sql(
                scope, tenant_id, project_id, agent_id,
                include_historical=include_historical,
            )
        if self.acl_mode == "enforce":
            policy = self.agent_policy(agent_id if acl_agent_id is None else acl_agent_id)
            acl_sql, acl_params = self._acl_predicate(policy, team_id)
            where = f"({where}) AND ({acl_sql})"
            params = [*params, *acl_params]
        if query:
            like = f"%{query}%"
            where += " AND (m.text LIKE ? OR m.tags LIKE ?)"
            params = [*params, like, like]
        if since is not None:
            where += " AND m.created_at >= ?"
            params = [*params, float(since)]
        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(1) FROM memory m WHERE {where}", params
                ).fetchone()[0]
            )
            rows = self._conn.execute(
                f"SELECT m.* FROM memory m WHERE {where} "
                "ORDER BY m.created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [self._row_to_item(row) for row in rows], total

    # --------------------------------------------------------------- delete
    def delete(
        self,
        *,
        tenant_id: str,
        record_id: str | None = None,
        project_id: str | None = None,
        agent_id: str | None = None,
        scope: str | None = None,
        team_id: str = "",
        acl_agent_id: str | None = None,
    ) -> int:
        acl_sql = ""
        acl_params: list[Any] = []
        if self.acl_mode == "enforce":
            policy = self.agent_policy(acl_agent_id if acl_agent_id is not None else (agent_id or ""))
            acl_sql, acl_params = self._acl_predicate(policy, team_id)
        if record_id:
            where = "id=? AND tenant_id=? AND deleted=0"
            params: list[Any] = [record_id, tenant_id]
            if acl_sql:
                where = f"({where}) AND ({acl_sql})"
                params.extend(acl_params)
            with self._lock, self._conn:
                row = self._conn.execute(
                    f"SELECT m.rowid FROM memory m WHERE {where}",
                    params,
                ).fetchone()
                if not row:
                    return 0
                self._delete_rowids([row["rowid"]], [record_id], tenant_id)
            return 1
        conds = ["tenant_id=?", "deleted=0"]
        params: list[Any] = [tenant_id]
        if project_id:
            conds.append("project_id=?")
            params.append(project_id)
        if agent_id:
            conds.append("agent_id=?")
            params.append(agent_id)
        if scope:
            conds.append("scope=?")
            params.append(_valid_scope(scope))
        if acl_sql:
            conds.append(f"({acl_sql})")
            params.extend(acl_params)
        with self._lock, self._conn:
            rows = self._conn.execute(
                f"SELECT m.rowid, m.id FROM memory m WHERE {' AND '.join(conds)}", params
            ).fetchall()
            if not rows:
                return 0
            self._delete_rowids(
                [r["rowid"] for r in rows], [r["id"] for r in rows], tenant_id
            )
        return len(rows)

    def _delete_rowids(
        self, rowids: list[int], ids: list[str], tenant_id: str
    ) -> None:
        for rowid, record_id in zip(rowids, ids):
            _row = self._conn.execute(
                "SELECT * FROM memory WHERE rowid=?", (rowid,)
            ).fetchone()
            if _row is not None:
                _old_v = (str(_row["val"] or "") if "val" in _row.keys() else "") or str(_row["text"] or "")
                self._log_mutation_locked(
                    action="delete", record_id=str(record_id),
                    old_id=str(record_id), actor=tenant_id,
                    entity=(str(_row["entity"] or "") if "entity" in _row.keys() else ""),
                    attr=(str(_row["attr"] or "") if "attr" in _row.keys() else ""),
                    old_val=_old_v, new_val=None, reason="forget",
                    source_ref=(str(_row["source_ref"] or "") if "source_ref" in _row.keys() else ""),
                    tenant_id=tenant_id,
                )
            self._conn.execute("DELETE FROM memory WHERE rowid=?", (rowid,))
            if self._fts:
                self._conn.execute("DELETE FROM memory_fts WHERE rowid=?", (rowid,))
            self._conn.execute(
                "DELETE FROM kg_edges WHERE tenant_id=? AND (src_id=? OR dst_id=?)",
                (tenant_id, record_id, record_id),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=tenant_id, action="forget",
                target=str(record_id), detail={"deleted": 1},
            )

    # --------------------------------------------------------------- buffer
    def buffer_ingest(
        self,
        *,
        tenant_id: str,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "agent",
        user_id: str = "",
        role: str = "user",
        text: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one conversational turn to the consolidation buffer."""
        content = str(text or "").strip()
        if not content:
            raise ValueError("text must not be empty")
        role = str(role or "user").strip().lower()[:32] or "user"
        now = time.time()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO turn_buffer(tenant_id, project_id, agent_id, scope,"
                " user_id, role, text, meta_json, created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    tenant_id,
                    project_id,
                    agent_id,
                    _valid_scope(scope),
                    user_id,
                    role,
                    content,
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                ),
            )
            rowid = int(cursor.lastrowid)
            self._log_audit_locked(
                tenant_id=tenant_id, actor=user_id or agent_id or tenant_id,
                action="ingest_turn", target=str(rowid),
                detail={
                    "role": role, "scope": _valid_scope(scope),
                    "project_id": project_id, "agent_id": agent_id,
                },
                ts=now,
            )
            count = int(
                self._conn.execute(
                    "SELECT COUNT(1) FROM turn_buffer WHERE tenant_id=?",
                    (tenant_id,),
                ).fetchone()[0]
            )
        return {"id": rowid, "buffer_count": count, "created_at": now}

    def buffer_status(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(1) AS total, MIN(rowid) AS oldest,"
                " MAX(created_at) AS latest FROM turn_buffer WHERE tenant_id=?",
                (tenant_id,),
            ).fetchone()
        return {
            "buffer_count": int(row["total"] or 0),
            "oldest_id": int(row["oldest"]) if row["oldest"] is not None else None,
            "latest_at": float(row["latest"]) if row["latest"] else 0.0,
        }

    def buffer_rows(self, tenant_id: str, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 500), 2000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT rowid, * FROM turn_buffer WHERE tenant_id=?"
                " ORDER BY rowid ASC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["meta_json"] or "{}")
            except (ValueError, TypeError):
                meta = {}
            out.append(
                {
                    "id": int(row["rowid"]),
                    "role": row["role"],
                    "text": row["text"],
                    "scope": row["scope"],
                    "project": row["project_id"],
                    "agent": row["agent_id"],
                    "user_id": row["user_id"],
                    "meta": meta,
                    "created_at": float(row["created_at"]),
                }
            )
        return out

    def buffer_clear(self, tenant_id: str, rowids: Iterable[int]) -> int:
        ids = [int(x) for x in rowids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM turn_buffer WHERE tenant_id=? AND rowid IN ({placeholders})",
                [tenant_id, *ids],
            )
            return int(cursor.rowcount or 0)

    # ------------------------------------------------------------ v3 P0
    @staticmethod
    def _candidate_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            proposal = json.loads(row["proposal_json"] or "{}")
            if not isinstance(proposal, dict):
                proposal = {}
        except (ValueError, TypeError):
            proposal = {}
        try:
            refs = json.loads(row["evidence_refs_json"] or "[]")
            if not isinstance(refs, list):
                refs = []
        except (ValueError, TypeError):
            refs = []
        return {
            "candidate_id": row["candidate_id"],
            "tenant_id": row["tenant_id"],
            "version": int(row["version"] or 1),
            "family": row["family"],
            "status": row["status"],
            "scope": row["scope"],
            "project": row["project_id"],
            "agent": row["agent_id"],
            "text": str(proposal.get("text") or ""),
            "proposal": proposal,
            "evidence_refs": refs,
            "target_ref": row["target_ref"],
            "reason": row["reason"] or "",
            "decision_reason": row["decision_reason"] or "",
            "created_by": row["created_by"] or "",
            "created_at": float(row["created_at"]),
            "decided_by": row["decided_by"] or "",
            "decided_at": (
                float(row["decided_at"]) if row["decided_at"] is not None else None
            ),
        }

    def propose_memory(
        self,
        *,
        tenant_id: str,
        text: str,
        scope: str = "agent",
        project_id: str = "",
        agent_id: str = "",
        user_id: str = "",
        tags: Any = None,
        meta: dict[str, Any] | None = None,
        dedupe_key: str = "",
        evidence_refs: Any = None,
        reason: str = "",
        created_by: str = "",
        target_ref: str | None = None,
        family: str = "memory",
        actor: str = "",
    ) -> dict[str, Any]:
        """Insert a pending candidate only. Never writes to live memories."""
        content = str(text or "").strip()
        if not content:
            raise ValueError("text must not be empty")
        scope = _valid_scope(scope)
        refs = _normalize_evidence_refs(evidence_refs)
        now = time.time()
        candidate_id = uuid.uuid4().hex
        key = str(dedupe_key or "").strip()[:200]
        proposal = {
            "text": content,
            "scope": scope,
            "project_id": project_id,
            "agent_id": agent_id,
            "user_id": user_id,
            "tags": _tags_csv(tags),
            "meta": meta if isinstance(meta, dict) else {},
            "dedupe_key": key,
        }
        creator = str(created_by or actor or user_id or agent_id or tenant_id)[:200]
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO memory_candidates(candidate_id, tenant_id, version,"
                " family, status, scope, project_id, agent_id, proposal_json,"
                " evidence_refs_json, target_ref, reason, decision_reason,"
                " created_by, created_at, decided_by, decided_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    candidate_id,
                    tenant_id,
                    1,
                    str(family or "memory")[:64],
                    "pending",
                    scope,
                    project_id,
                    agent_id,
                    json.dumps(proposal, ensure_ascii=False),
                    json.dumps(refs, ensure_ascii=False),
                    (str(target_ref) if target_ref else None),
                    str(reason or "")[:1000],
                    "",
                    creator,
                    now,
                    "",
                    None,
                ),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=creator, action="propose_memory",
                target=candidate_id,
                detail={
                    "scope": scope,
                    "project_id": project_id,
                    "agent_id": agent_id,
                    "evidence_count": len(refs),
                    "reason": str(reason or "")[:500],
                },
                ts=now,
            )
            row = self._conn.execute(
                "SELECT * FROM memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
        return {"ok": True, "candidate": self._candidate_to_dict(row)}

    def list_candidates(
        self,
        *,
        tenant_id: str,
        status: str = "pending",
        scope: str = "",
        project_id: str = "",
        agent_id: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        limit = max(1, min(int(limit or 50), 500))
        offset = max(0, int(offset or 0))
        conds = ["tenant_id=?"]
        params: list[Any] = [tenant_id]
        status_s = str(status or "").strip().lower()
        if status_s and status_s not in ("all", "*"):
            conds.append("status=?")
            params.append(status_s)
        if scope:
            conds.append("scope=?")
            params.append(_valid_scope(scope))
        if project_id:
            conds.append("project_id=?")
            params.append(str(project_id))
        if agent_id:
            conds.append("agent_id=?")
            params.append(str(agent_id))
        where = " AND ".join(conds)
        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(1) FROM memory_candidates WHERE {where}", params
                ).fetchone()[0]
            )
            rows = self._conn.execute(
                f"SELECT * FROM memory_candidates WHERE {where}"
                " ORDER BY created_at DESC, candidate_id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [self._candidate_to_dict(r) for r in rows], total

    def review_candidate(
        self,
        *,
        tenant_id: str,
        candidate_id: str,
        decision: str,
        reason: str = "",
        reviewer: str = "",
        expected_version: Any = None,
    ) -> dict[str, Any]:
        decision_s = str(decision or "").strip().lower()
        if decision_s in ("approve", "approved"):
            normalized = "approved"
        elif decision_s in ("reject", "rejected"):
            normalized = "rejected"
        else:
            return {"ok": False, "error": "decision must be approve or reject"}
        now = time.time()
        actor = str(reviewer or tenant_id)[:200]
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM memory_candidates WHERE candidate_id=? AND tenant_id=?",
                (candidate_id, tenant_id),
            ).fetchone()
            if row is None:
                return {"ok": False, "error": "candidate not found"}
            status = str(row["status"] or "pending")
            if status != "pending":
                return {
                    "ok": False,
                    "error": f"candidate is not pending (status={status})",
                }
            if expected_version is not None:
                try:
                    expected = int(expected_version)
                except (TypeError, ValueError):
                    return {"ok": False, "error": "invalid expected_version"}
                if expected != int(row["version"] or 1):
                    return {"ok": False, "error": "version conflict"}
            if normalized == "rejected":
                decision_reason = str(reason or "")[:1000]
                self._conn.execute(
                    "UPDATE memory_candidates SET status='rejected',"
                    " decision_reason=?, decided_by=?, decided_at=?"
                    " WHERE candidate_id=?",
                    (decision_reason, actor, now, candidate_id),
                )
                self._log_audit_locked(
                    tenant_id=tenant_id, actor=actor, action="reject_candidate",
                    target=candidate_id, detail={"reason": decision_reason}, ts=now,
                )
                updated = self._conn.execute(
                    "SELECT * FROM memory_candidates WHERE candidate_id=?",
                    (candidate_id,),
                ).fetchone()
                return {
                    "ok": True,
                    "decision": "rejected",
                    "candidate": self._candidate_to_dict(updated),
                    "memory_id": None,
                    "revision": None,
                }
            try:
                proposal = json.loads(row["proposal_json"] or "{}")
                if not isinstance(proposal, dict):
                    proposal = {}
            except (ValueError, TypeError):
                proposal = {}
            content = str(proposal.get("text") or "").strip()
            if not content:
                return {"ok": False, "error": "candidate proposal has empty text"}
            try:
                scope = _valid_scope(str(proposal.get("scope") or "agent"))
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            try:
                refs = json.loads(row["evidence_refs_json"] or "[]")
                if not isinstance(refs, list):
                    refs = []
            except (ValueError, TypeError):
                refs = []
            tags_csv = str(proposal.get("tags") or "")
            meta_obj = (
                proposal.get("meta")
                if isinstance(proposal.get("meta"), dict)
                else {}
            )
            project_id = str(proposal.get("project_id") or row["project_id"] or "")
            agent_id = str(proposal.get("agent_id") or row["agent_id"] or "")
            user_id = str(proposal.get("user_id") or "")
            key = str(proposal.get("dedupe_key") or "")[:200]
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]
            tokens = tokenize_text(content + " " + tags_csv.replace(",", " "))
            importance = _infer_importance(tags_csv)
            memory_id = uuid.uuid4().hex
            refs_json = json.dumps(refs, ensure_ascii=False)
            source_ref = str(proposal.get("source_ref") or f"candidate:{candidate_id}")
            entity_s = str(proposal.get("entity") or "")
            attr_s = str(proposal.get("attr") or "")
            val_s = str(proposal.get("val") or "")
            cursor = self._conn.execute(
                "INSERT INTO memory(id, tenant_id, project_id, agent_id, scope,"
                " user_id, text, tags, meta_json, embedding, embedding_dim, hash,"
                " dedupe_key, created_at, updated_at, deleted, valid_from,"
                " valid_until, supersedes_id, importance, access_count,"
                " last_accessed_at, ttl_days, archived, entity, attr, val,"
                " source_ref, revision, evidence_refs)"
                " VALUES(?,?,?,?,?,?,?,?,?,NULL,0,?,?,?,?,0,?,NULL,NULL,?,0,"
                "NULL,NULL,0,?,?,?,?,1,?)",
                (
                    memory_id,
                    tenant_id,
                    project_id,
                    agent_id,
                    scope,
                    user_id,
                    content,
                    tags_csv,
                    json.dumps(meta_obj, ensure_ascii=False),
                    digest,
                    key,
                    now,
                    now,
                    now,
                    importance,
                    entity_s,
                    attr_s,
                    val_s,
                    source_ref,
                    refs_json,
                ),
            )
            rowid = cursor.lastrowid
            if self._fts and tokens:
                self._conn.execute(
                    "INSERT INTO memory_fts(rowid, tokens) VALUES(?,?)",
                    (rowid, tokens),
                )
            if refs:
                self._insert_evidence_locked(
                    memory_id=memory_id, memory_revision=1, refs=refs, now=now,
                )
            self._log_mutation_locked(
                action="insert", record_id=memory_id, old_id=None, actor=actor,
                entity=entity_s, attr=attr_s, old_val=None, new_val=content,
                reason=f"candidate_approved:{candidate_id}",
                source_ref=source_ref, ts=now, tenant_id=tenant_id,
            )
            decision_reason = str(reason or "")[:1000]
            self._conn.execute(
                "UPDATE memory_candidates SET status='approved',"
                " decision_reason=?, decided_by=?, decided_at=?"
                " WHERE candidate_id=?",
                (decision_reason, actor, now, candidate_id),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="approve_candidate",
                target=candidate_id,
                detail={
                    "memory_id": memory_id,
                    "revision": 1,
                    "evidence_count": len(refs),
                    "decision_reason": decision_reason,
                },
                ts=now,
            )
            updated = self._conn.execute(
                "SELECT * FROM memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
            memory_row = self._conn.execute(
                "SELECT * FROM memory WHERE id=?", (memory_id,)
            ).fetchone()
            return {
                "ok": True,
                "decision": "approved",
                "candidate": self._candidate_to_dict(updated),
                "memory_id": memory_id,
                "revision": 1,
                "item": self._row_to_item(memory_row),
                "evidence_refs": refs,
            }

    def list_evidence(
        self, *, memory_id: str | None = None, limit: int = 200,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 200), 1000))
        with self._lock:
            if memory_id:
                rows = self._conn.execute(
                    "SELECT * FROM memory_evidence WHERE memory_id=?"
                    " ORDER BY id ASC LIMIT ?",
                    (memory_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memory_evidence ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "memory_id": r["memory_id"],
                "memory_revision": int(r["memory_revision"]),
                "source_type": r["source_type"],
                "source_id": r["source_id"],
                "source_revision": r["source_revision"],
                "quote_or_locator": r["quote_or_locator"],
                "digest": r["digest"],
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def list_audit(
        self, *, tenant_id: str | None = None, limit: int = 50,
        since_ts: float | None = None, action: str | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 50), 500))
        conds: list[str] = []
        params: list[Any] = []
        if tenant_id:
            conds.append("tenant_id=?")
            params.append(tenant_id)
        if since_ts is not None:
            conds.append("ts >= ?")
            params.append(float(since_ts))
        if action:
            conds.append("action = ?")
            params.append(str(action))
        where = (" WHERE " + " AND ".join(conds)) if conds else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM audit_log{where} ORDER BY id DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                detail = json.loads(r["detail_json"] or "{}")
                if not isinstance(detail, dict):
                    detail = {}
            except (ValueError, TypeError):
                detail = {}
            out.append({
                "id": int(r["id"]),
                "ts": float(r["ts"]),
                "tenant_id": r["tenant_id"] or "",
                "actor": r["actor"] or "",
                "action": r["action"],
                "target": r["target"] or "",
                "detail": detail,
            })
        return out

    # ---------------------------------------------------- v3 P1 management
    @staticmethod
    def _scope_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            refs = json.loads(row["context_refs_json"] or "[]")
            if not isinstance(refs, list):
                refs = []
        except (ValueError, TypeError):
            refs = []
        return {
            "scope_id": row["scope_id"], "title": row["title"],
            "summary": row["summary"] or "",
            "parent_scope_id": row["parent_scope_id"] or "",
            "context_refs": refs, "version": int(row["version"] or 1),
            "created_at": (float(row["created_at"]) if row["created_at"] is not None else None),
            "updated_at": (float(row["updated_at"]) if row["updated_at"] is not None else None),
        }

    def get_scope(self, scope_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scopes WHERE scope_id=?", (str(scope_id or ""),)
            ).fetchone()
        return self._scope_to_dict(row) if row else None

    def list_scopes(self, *, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 500), 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scopes ORDER BY scope_id LIMIT ?", (limit,)
            ).fetchall()
        return [self._scope_to_dict(row) for row in rows]

    def upsert_scope(
        self, *, scope_id: str, title: str, summary: str = "",
        parent_scope_id: str = "", context_refs: Any = None,
        expected_version: Any = None, tenant_id: str = "", actor: str = "",
    ) -> dict[str, Any]:
        sid = str(scope_id or "").strip()[:200]
        if not sid:
            raise ValueError("scope_id must not be empty")
        title_s = str(title or "").strip()[:500]
        if not title_s:
            raise ValueError("title must not be empty")
        refs = _json_list(context_refs, field="context_refs")
        now = time.time()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT * FROM scopes WHERE scope_id=?", (sid,)
            ).fetchone()
            if existing is not None and expected_version is not None:
                try:
                    expected = int(expected_version)
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid expected_version") from exc
                if expected != int(existing["version"] or 1):
                    raise ValueError("version conflict")
            version = int(existing["version"] or 1) + 1 if existing is not None else 1
            created_at = float(existing["created_at"] or now) if existing is not None else now
            self._conn.execute(
                "INSERT INTO scopes(scope_id,title,summary,parent_scope_id,"
                " context_refs_json,version,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(scope_id) DO UPDATE SET title=excluded.title,"
                " summary=excluded.summary,parent_scope_id=excluded.parent_scope_id,"
                " context_refs_json=excluded.context_refs_json,version=excluded.version,"
                " updated_at=excluded.updated_at",
                (sid, title_s, str(summary or "")[:2000],
                 str(parent_scope_id or "")[:200], json.dumps(refs, ensure_ascii=False),
                 version, created_at, now),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="scope_upsert", target=sid,
                detail={"version": version}, ts=now,
            )
            row = self._conn.execute("SELECT * FROM scopes WHERE scope_id=?", (sid,)).fetchone()
        return self._scope_to_dict(row)

    def delete_scope(self, scope_id: str, *, tenant_id: str = "", actor: str = "") -> bool:
        sid = str(scope_id or "")
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM scopes WHERE scope_id=?", (sid,))
            if not cur.rowcount:
                return False
            bindings = int(self._conn.execute(
                "DELETE FROM scope_bindings WHERE scope_id=?", (sid,)
            ).rowcount or 0)
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="scope_delete", target=sid,
                detail={"removed_bindings": bindings},
            )
        return True

    @staticmethod
    def _binding_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]), "integration": row["integration"],
            "kind": row["kind"], "external_id": row["external_id"],
            "scope_id": row["scope_id"],
            "created_at": (float(row["created_at"]) if row["created_at"] is not None else None),
        }

    def get_binding(self, binding_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scope_bindings WHERE id=?", (int(binding_id),)
            ).fetchone()
        return self._binding_to_dict(row) if row else None

    def list_bindings(
        self, *, integration: str = "", kind: str = "", scope_id: str = "",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        conds: list[str] = []
        params: list[Any] = []
        for column, value in (("integration", integration), ("kind", kind), ("scope_id", scope_id)):
            if value:
                conds.append(f"{column}=?")
                params.append(str(value))
        where = " WHERE " + " AND ".join(conds) if conds else ""
        limit = max(1, min(int(limit or 500), 1000))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM scope_bindings{where} ORDER BY id LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [self._binding_to_dict(row) for row in rows]

    def upsert_binding(
        self, *, integration: str, kind: str, external_id: str, scope_id: str,
        tenant_id: str = "", actor: str = "",
    ) -> dict[str, Any]:
        values = [str(integration or "").strip(), str(kind or "").strip(),
                  str(external_id or "").strip(), str(scope_id or "").strip()]
        if not all(values):
            raise ValueError("integration, kind, external_id and scope_id are required")
        integration_s, kind_s, external_s, scope_s = values
        now = time.time()
        with self._lock, self._conn:
            if self._conn.execute(
                "SELECT 1 FROM scopes WHERE scope_id=?", (scope_s,)
            ).fetchone() is None:
                raise ValueError("scope not found")
            self._conn.execute(
                "INSERT INTO scope_bindings(integration,kind,external_id,scope_id,created_at)"
                " VALUES(?,?,?,?,?) ON CONFLICT(integration,kind,external_id)"
                " DO UPDATE SET scope_id=excluded.scope_id",
                (integration_s[:200], kind_s[:200], external_s[:500], scope_s[:200], now),
            )
            row = self._conn.execute(
                "SELECT * FROM scope_bindings WHERE integration=? AND kind=? AND external_id=?",
                (integration_s[:200], kind_s[:200], external_s[:500]),
            ).fetchone()
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="binding_upsert",
                target=str(row["id"]), detail={"scope_id": scope_s}, ts=now,
            )
        return self._binding_to_dict(row)

    def delete_binding(self, binding_id: int, *, tenant_id: str = "", actor: str = "") -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM scope_bindings WHERE id=?", (int(binding_id),))
            if not cur.rowcount:
                return False
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="binding_delete",
                target=str(binding_id),
            )
        return True

    def get_loadout(self, agent_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_loadouts WHERE agent_id=?", (str(agent_id or ""),)
            ).fetchone()
        return self._policy_from_row(row, agent_id) if row else None

    def list_loadouts(self, *, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 500), 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_loadouts ORDER BY agent_id LIMIT ?", (limit,)
            ).fetchall()
        return [self._policy_from_row(row, row["agent_id"]) for row in rows]

    def upsert_loadout(
        self, *, agent_id: str, role: Any = None, scopes: Any = None,
        max_layer: Any = None, max_items: Any = None, max_chars: Any = None,
        read_only: Any = None, can_propose: Any = None,
        include_tags: Any = None, exclude_tags: Any = None,
        expected_version: Any = None, tenant_id: str = "", actor: str = "",
    ) -> dict[str, Any]:
        aid = str(agent_id or "").strip()[:200]
        if not aid:
            raise ValueError("agent_id must not be empty")
        now = time.time()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT * FROM agent_loadouts WHERE agent_id=?", (aid,)
            ).fetchone()
            current = self._policy_from_row(existing, aid)
            if existing is not None and expected_version is not None:
                try:
                    expected = int(expected_version)
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid expected_version") from exc
                if expected != int(existing["version"] or 1):
                    raise ValueError("version conflict")
            role_s = str(role if role is not None else current["role"] or "reader").strip()[:100]
            if not role_s:
                raise ValueError("role must not be empty")
            scope_values = _json_list(
                scopes if scopes is not None else (current["scopes"] if existing is not None else []),
                field="scopes", strings=True,
            )
            layer_s = _valid_layer(
                max_layer if max_layer is not None else (current["max_layer"] if existing is not None else "L2")
            )
            items = _bounded_int(
                max_items if max_items is not None else (current["max_items"] if existing is not None else 10),
                field="max_items", low=1, high=100,
            )
            chars = _bounded_int(
                max_chars if max_chars is not None else (current["max_chars"] if existing is not None else 4000),
                field="max_chars", low=1, high=1000000,
            )
            ro_value = read_only if read_only is not None else (current["read_only"] if existing is not None else True)
            cp_value = can_propose if can_propose is not None else (current["can_propose"] if existing is not None else True)
            include = _json_list(
                include_tags if include_tags is not None else (current["include_tags"] if existing is not None else []),
                field="include_tags", strings=True,
            )
            exclude = _json_list(
                exclude_tags if exclude_tags is not None else (current["exclude_tags"] if existing is not None else []),
                field="exclude_tags", strings=True,
            )
            version = int(existing["version"] or 1) + 1 if existing is not None else 1
            self._conn.execute(
                "INSERT INTO agent_loadouts(agent_id,role,scopes_json,max_layer,max_items,"
                " max_chars,read_only,can_propose,include_tags_json,exclude_tags_json,version,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(agent_id) DO UPDATE SET"
                " role=excluded.role,scopes_json=excluded.scopes_json,max_layer=excluded.max_layer,"
                " max_items=excluded.max_items,max_chars=excluded.max_chars,read_only=excluded.read_only,"
                " can_propose=excluded.can_propose,include_tags_json=excluded.include_tags_json,"
                " exclude_tags_json=excluded.exclude_tags_json,version=excluded.version,"
                " updated_at=excluded.updated_at",
                (aid, role_s, json.dumps(scope_values, ensure_ascii=False), layer_s, items, chars,
                 _db_bool(ro_value), _db_bool(cp_value), json.dumps(include, ensure_ascii=False),
                 json.dumps(exclude, ensure_ascii=False), version, now),
            )
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="loadout_upsert", target=aid,
                detail={"version": version, "role": role_s, "read_only": _db_bool(ro_value)},
                ts=now,
            )
            row = self._conn.execute(
                "SELECT * FROM agent_loadouts WHERE agent_id=?", (aid,)
            ).fetchone()
        return self._policy_from_row(row, aid)

    def delete_loadout(self, agent_id: str, *, tenant_id: str = "", actor: str = "") -> bool:
        aid = str(agent_id or "")
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM agent_loadouts WHERE agent_id=?", (aid,))
            if not cur.rowcount:
                return False
            self._log_audit_locked(
                tenant_id=tenant_id, actor=actor, action="loadout_delete", target=aid,
            )
        return True

    # ----------------------------------------------------------------- stat
    def stats(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(1) AS total, "
                "SUM(CASE WHEN scope='global' THEN 1 ELSE 0 END) AS g, "
                "SUM(CASE WHEN scope='project' THEN 1 ELSE 0 END) AS p, "
                "SUM(CASE WHEN scope='agent' THEN 1 ELSE 0 END) AS a, "
                "COUNT(DISTINCT project_id) AS projects, "
                "COUNT(DISTINCT agent_id) AS agents, "
                "MAX(created_at) AS latest "
                "FROM memory WHERE tenant_id=? AND deleted=0",
                (tenant_id,),
            ).fetchone()
            edges = int(
                self._conn.execute(
                    "SELECT COUNT(1) FROM kg_edges WHERE tenant_id=?", (tenant_id,)
                ).fetchone()[0]
            )
            active = int(
                self._conn.execute(
                    "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND deleted=0 "
                    "AND valid_until IS NULL AND COALESCE(archived,0)=0",
                    (tenant_id,),
                ).fetchone()[0]
            )
            orphan_n = int(
                self._conn.execute(
                    "SELECT COUNT(1) FROM memory WHERE tenant_id=? AND deleted=0 "
                    "AND valid_until IS NULL AND COALESCE(archived,0)=0 "
                    "AND COALESCE(source_ref,'')=''",
                    (tenant_id,),
                ).fetchone()[0]
            )
            mutation_n = int(
                self._conn.execute(
                    "SELECT COUNT(1) FROM mutation_log WHERE tenant_id=?", (tenant_id,)
                ).fetchone()[0]
            )
        try:
            size = self.db_path.stat().st_size
        except OSError:
            size = 0
        return {
            "total": int(row["total"] or 0),
            "by_scope": {
                "global": int(row["g"] or 0),
                "project": int(row["p"] or 0),
                "agent": int(row["a"] or 0),
            },
            "projects": int(row["projects"] or 0),
            "agents": int(row["agents"] or 0),
            "latest": float(row["latest"]) if row["latest"] else 0.0,
            "kg_edges": edges,
            "fts5": self._fts,
            "db_size": size,
            "db_path": str(self.db_path),
            "active": active,
            "historical": max(0, int(row["total"] or 0) - active),
            "orphan_source": orphan_n,
            "mutation_log": mutation_n,
        }

    def gc(self, dry_run: bool = False, tenant_id: str | None = None) -> dict[str, Any]:
        """Controlled archival GC (never hard-deletes).

        (a) TTL expiry: rows whose ttl has elapsed get ``valid_until=now``.
        (b) Archival: low-importance rows superseded >30d ago, or very-low
        importance rows untouched >120d, get ``archived=1``.
        With ``dry_run=True`` only candidate counts/ids are reported.
        Optional ``tenant_id`` limits both selection and mutation to one tenant.
        """
        now = time.time()
        tenant_cond = " AND tenant_id=?" if tenant_id is not None else ""
        tenant_params: tuple[Any, ...] = (str(tenant_id),) if tenant_id is not None else ()
        with self._lock:
            expired_ids = [
                str(r[0]) for r in self._conn.execute(
                    "SELECT id FROM memory WHERE deleted=0 AND ttl_days IS NOT NULL "
                    "AND valid_until IS NULL "
                    "AND (? - COALESCE(valid_from, created_at)) > ttl_days*86400.0"
                    + tenant_cond +
                    " ORDER BY created_at",
                    (now, *tenant_params),
                ).fetchall()
            ]
            archived_ids = [
                str(r[0]) for r in self._conn.execute(
                    "SELECT id FROM memory WHERE deleted=0 AND COALESCE(archived,0)=0 "
                    "AND COALESCE(importance,0.5) < 0.6 AND ("
                    "(valid_until IS NOT NULL AND (? - valid_until) > 30*86400.0) OR "
                    "(COALESCE(importance,0.5) < 0.25 "
                    "AND (? - COALESCE(last_accessed_at, created_at)) > 120*86400.0)"
                    ")"
                    + tenant_cond +
                    " ORDER BY created_at",
                    (now, now, *tenant_params),
                ).fetchall()
            ]
            if not dry_run:
                with self._conn:
                    for rid in expired_ids:
                        _row = self._conn.execute(
                            "SELECT * FROM memory WHERE id=?", (rid,)
                        ).fetchone()
                        self._conn.execute(
                            "UPDATE memory SET valid_until=? WHERE id=? AND valid_until IS NULL",
                            (now, rid),
                        )
                        if _row is not None:
                            _old_v = (str(_row["val"] or "") if "val" in _row.keys() else "") or str(_row["text"] or "")
                            self._log_mutation_locked(
                                action="expire", record_id=str(rid),
                                old_id=str(rid), actor="gc",
                                entity=(str(_row["entity"] or "") if "entity" in _row.keys() else ""),
                                attr=(str(_row["attr"] or "") if "attr" in _row.keys() else ""),
                                old_val=_old_v, new_val=None, reason="ttl_expired",
                                source_ref=(str(_row["source_ref"] or "") if "source_ref" in _row.keys() else ""),
                                ts=now, tenant_id=str(_row["tenant_id"] or ""),
                            )
                    for rid in archived_ids:
                        _row = self._conn.execute(
                            "SELECT * FROM memory WHERE id=?", (rid,)
                        ).fetchone()
                        self._conn.execute(
                            "UPDATE memory SET archived=1 WHERE id=? AND COALESCE(archived,0)=0",
                            (rid,),
                        )
                        if _row is not None:
                            _old_v = (str(_row["val"] or "") if "val" in _row.keys() else "") or str(_row["text"] or "")
                            self._log_mutation_locked(
                                action="archive", record_id=str(rid),
                                old_id=str(rid), actor="gc",
                                entity=(str(_row["entity"] or "") if "entity" in _row.keys() else ""),
                                attr=(str(_row["attr"] or "") if "attr" in _row.keys() else ""),
                                old_val=_old_v, new_val=None, reason="gc_archive",
                                source_ref=(str(_row["source_ref"] or "") if "source_ref" in _row.keys() else ""),
                                ts=now, tenant_id=str(_row["tenant_id"] or ""),
                            )
        return {
            "dry_run": bool(dry_run),
            "expired_ttl": len(expired_ids),
            "expired": len(expired_ids),
            "ttl_expired": len(expired_ids),
            "expired_ttl_ids": expired_ids,
            "expired_ids": expired_ids,
            "archived": len(archived_ids),
            "archived_ids": archived_ids,
            "now": now,
        }

    def backup_to(self, target: str | Path) -> Path:
        target_p = Path(target)
        target_p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target_p.name}.", suffix=".tmp", dir=target_p.parent
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            with self._lock:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.execute("VACUUM INTO ?", (str(tmp),))
            if os.name != "nt":
                os.chmod(tmp, 0o600)
            os.replace(tmp, target_p)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        return target_p

    def checkpoint(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
