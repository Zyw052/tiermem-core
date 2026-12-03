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
import math
import re
import sqlite3
import threading
import time
import uuid
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence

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


class MemoryEngine:
    def __init__(self, db_path: str | Path, *, half_life_days: float = 30.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.half_life_days = float(half_life_days or 30.0)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._fts = False
        self._init()

    # --------------------------------------------------------------- schema
    def _init(self) -> None:
        with self._lock, self._conn:
            conn = self._conn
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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_dedupe "
                "ON memory(tenant_id, project_id, agent_id, scope, dedupe_key)"
            )
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts "
                    "USING fts5(tokens, tokenize='unicode61')"
                )
                self._fts = True
            except sqlite3.OperationalError:
                self._fts = False

    # ------------------------------------------------------------- helpers
    def _visible_sql(
        self, scope: str, tenant_id: str, project_id: str, agent_id: str
    ) -> tuple[str, list[Any]]:
        scope = _valid_scope(scope)
        if scope == "global":
            return (
                "m.deleted=0 AND m.tenant_id=? AND m.scope='global'",
                [tenant_id],
            )
        if scope == "project":
            return (
                "m.deleted=0 AND m.tenant_id=? AND (m.scope='global' OR "
                "(m.scope='project' AND m.project_id=?))",
                [tenant_id, project_id],
            )
        return (
            "m.deleted=0 AND m.tenant_id=? AND (m.scope='global' OR "
            "(m.scope='project' AND m.project_id=?) OR "
            "(m.scope='agent' AND m.project_id=? AND m.agent_id=?))",
            [tenant_id, project_id, project_id, agent_id],
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row, score: float | None = None) -> dict[str, Any]:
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
        }
        if score is not None:
            item["score"] = round(float(score), 6)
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
    ) -> dict[str, Any]:
        """Insert or upsert one memory, returning ``{id, action, ...}``.

        Dedupe order (same tenant/project/agent/scope only):
          1. exact ``dedupe_key`` match;
          2. identical content hash;
          3. near-exact normalized content (whitespace/punctuation/tiny drift).
        An upsert refreshes text, tags, meta, embedding and timestamps in place
        so repeated writes never bloat the database.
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
            if existing is not None:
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
                self._conn.execute(
                    "UPDATE memory SET text=?, tags=?, meta_json=?, embedding=?,"
                    " embedding_dim=?, hash=?, dedupe_key=?, created_at=?, updated_at=?"
                    " WHERE rowid=?",
                    (
                        content,
                        tags_csv,
                        json.dumps(meta or {}, ensure_ascii=False),
                        new_blob,
                        new_dim,
                        digest,
                        stored_key,
                        now,
                        now,
                        rowid,
                    ),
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
                }

            record_id = uuid.uuid4().hex
            cursor = self._conn.execute(
                "INSERT INTO memory(id, tenant_id, project_id, agent_id, scope, user_id,"
                " text, tags, meta_json, embedding, embedding_dim, hash, dedupe_key,"
                " created_at, updated_at, deleted) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (
                    record_id,
                    tenant_id,
                    project_id,
                    agent_id,
                    scope,
                    user_id,
                    content,
                    tags_csv,
                    json.dumps(meta or {}, ensure_ascii=False),
                    blob,
                    len(vector),
                    digest,
                    key,
                    now,
                    now,
                ),
            )
            rowid = cursor.lastrowid
            if self._fts and tokens:
                self._conn.execute(
                    "INSERT INTO memory_fts(rowid, tokens) VALUES(?,?)", (rowid, tokens)
                )
            self._link_related(tenant_id, project_id, record_id, related_to, now)
        return {
            "id": record_id,
            "action": "inserted",
            "scope": scope,
            "dedupe_key": key,
            "embedded": bool(vector),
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
        """Return the newest matching row in the same partition, if any."""
        where = (
            "tenant_id=? AND project_id=? AND agent_id=? AND scope=? AND deleted=0"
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

    def search(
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
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 6), 100))
        where, params = self._visible_sql(scope, tenant_id, project_id, agent_id)
        text = str(query or "").strip()
        rows: list[sqlite3.Row] = []
        lexical: dict[str, float] = {}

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
                        best = min(float(r["rank"]) for r in raw)
                        span = max(1e-6, max(float(r["rank"]) for r in raw) - best)
                        for r in raw:
                            lexical[r["id"]] = 1.0 - (float(r["rank"]) - best) / span
            if not rows and text:
                like = f"%{text}%"
                rows = self._conn.execute(
                    f"SELECT m.* FROM memory m WHERE {where} AND (m.text LIKE ? OR m.tags LIKE ?) "
                    "ORDER BY created_at DESC LIMIT ?",
                    [*params, like, like, limit * 8],
                ).fetchall()
            if not rows and not text:
                rows = self._conn.execute(
                    f"SELECT m.* FROM memory m WHERE {where} ORDER BY m.created_at DESC LIMIT ?",
                    [*params, limit * 8],
                ).fetchall()

        if not rows:
            return []

        half_life = float(
            self.half_life_days if half_life_days is None else half_life_days
        ) or 30.0
        now = time.time()
        has_vec = bool(query_vector)
        scored: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            if row["id"] in lexical:
                lex = lexical[row["id"]]
            else:
                lex = 1.0 - (index / max(1, len(rows))) if text else 0.0
            age_days = max(0.0, now - float(row["created_at"])) / 86400.0
            decay = 0.5 ** (age_days / half_life)
            vec = 0.0
            if has_vec and row["embedding"]:
                vec = max(0.0, cosine(query_vector, unpack_vector(row["embedding"])))
            if has_vec:
                score = 0.40 * lex + 0.35 * vec + 0.20 * decay
            elif text:
                score = 0.70 * lex + 0.30 * decay
            else:
                score = 0.80 * decay
            scored.append({"row": row, "score": score, "decay": decay})

        self._apply_kg_boost(scored, tenant_id, project_id)
        scored.sort(key=lambda item: (item["score"], float(item["row"]["created_at"])), reverse=True)
        return [
            self._row_to_item(item["row"], item["score"])
            for item in scored[:limit]
        ]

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
                f"WHERE tenant_id=? AND project_id=? AND (src_id IN ({placeholders}) "
                f"OR dst_id IN ({placeholders})) LIMIT 200",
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
            item["score"] = min(1.0, item["score"] + 0.08 * max(0.0, min(weight, 2.0)))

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
    ) -> tuple[list[dict[str, Any]], int]:
        limit = max(1, min(int(limit or 50), 500))
        offset = max(0, int(offset or 0))
        where, params = self._visible_sql(scope, tenant_id, project_id, agent_id)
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
    ) -> int:
        if record_id:
            with self._lock, self._conn:
                row = self._conn.execute(
                    "SELECT rowid FROM memory WHERE id=? AND tenant_id=? AND deleted=0",
                    (record_id, tenant_id),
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
        with self._lock, self._conn:
            rows = self._conn.execute(
                f"SELECT rowid, id FROM memory WHERE {' AND '.join(conds)}", params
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
            self._conn.execute("DELETE FROM memory WHERE rowid=?", (rowid,))
            if self._fts:
                self._conn.execute("DELETE FROM memory_fts WHERE rowid=?", (rowid,))
            self._conn.execute(
                "DELETE FROM kg_edges WHERE tenant_id=? AND (src_id=? OR dst_id=?)",
                (tenant_id, record_id, record_id),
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
        }

    def backup_to(self, target: str | Path) -> Path:
        target_p = Path(target)
        target_p.parent.mkdir(parents=True, exist_ok=True)
        if target_p.exists():
            target_p.unlink()
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.execute("VACUUM INTO ?", (str(target_p),))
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
