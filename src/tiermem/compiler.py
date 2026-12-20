"""Pre-dispatch Context Compiler for TierMem (Layer 2).

Deterministic, hot-path recall and compaction under a strict <2.1s budget:

  scope filter -> guardrails pinned first (never truncated)
  -> BM25 + optional BAAI/bge-m3 vector + 1-hop KG recall (<=350ms budget)
  -> deterministic rank + MMR diversity
  -> optional Stage-2 reranker (hard timeout + circuit breaker, fail-open)
  -> compact pack_text (guardrails first, memories next, edges last).

Good path is read-only by default (``dry_run=True``) so hot-path reads never
mutate counters or audit logs. Optional reranking reorders only; it never
generates text, and any timeout/error keeps the deterministic order.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx

from .kg import _norm_key

logger = logging.getLogger("tiermem.compiler")

_FACT_BOOST_TAGS = {
    "guardrail", "rule", "policy", "decision", "preference", "architecture",
    "safety", "freeze", "pitfall", "root_cause", "root-cause", "constraint",
    "config", "convention", "design",
}
_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


class RerankCircuitBreaker:
    """Simple consecutive-failure circuit breaker for the optional reranker."""

    def __init__(self, threshold: int = 3, cooldown_s: float = 60.0) -> None:
        self.threshold = max(1, int(threshold))
        self.cooldown_s = float(cooldown_s)
        self.failures = 0
        self.open_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self.open_until

    def record_success(self) -> None:
        self.failures = 0
        self.open_until = 0.0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.monotonic() + self.cooldown_s

    def state(self) -> str:
        if not self.allow():
            return "open"
        return "closed" if self.failures == 0 else "half_open"


_DEFAULT_BREAKERS: dict[str, RerankCircuitBreaker] = {}
_RERANK_CLIENTS: dict[int, tuple[Any, asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}
_RERANK_LOCK: asyncio.Lock | None = None
_RERANK_LOCK_LOOP: asyncio.AbstractEventLoop | None = None


def _rerank_lock(loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
    global _RERANK_LOCK, _RERANK_LOCK_LOOP
    if _RERANK_LOCK is None or _RERANK_LOCK_LOOP is not loop:
        _RERANK_LOCK = asyncio.Lock()
        _RERANK_LOCK_LOOP = loop
    return _RERANK_LOCK


async def _get_rerank_client(transport: Any) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    key = 0 if transport is None else id(transport)
    async with _rerank_lock(loop):
        stale = [
            entry_key for entry_key, (_t, entry_loop, _c) in _RERANK_CLIENTS.items()
            if entry_loop is not loop
        ]
        for entry_key in stale:
            _transport, entry_loop, old_client = _RERANK_CLIENTS.pop(entry_key)
            if not old_client.is_closed and (entry_loop is None or not entry_loop.is_closed()):
                try:
                    await old_client.aclose()
                except Exception:  # noqa: BLE001 - stale-loop cleanup is best effort
                    pass
        entry = _RERANK_CLIENTS.get(key)
        if entry is not None:
            _transport, _entry_loop, client = entry
            if not client.is_closed:
                return client
            _RERANK_CLIENTS.pop(key, None)
        kwargs: dict[str, Any] = {}
        if transport is not None:
            kwargs["transport"] = transport
        client = httpx.AsyncClient(**kwargs)
        _RERANK_CLIENTS[key] = (transport, loop, client)
        return client


async def aclose_rerank_clients() -> None:
    entries = list(_RERANK_CLIENTS.values())
    _RERANK_CLIENTS.clear()
    for _transport, entry_loop, client in entries:
        if not client.is_closed and (entry_loop is None or not entry_loop.is_closed()):
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001 - shutdown cleanup is best effort
                pass


def _breaker_for(key: str) -> RerankCircuitBreaker:
    breaker = _DEFAULT_BREAKERS.get(key)
    if breaker is None:
        breaker = RerankCircuitBreaker()
        _DEFAULT_BREAKERS[key] = breaker
    return breaker


def _tokens(value: Any) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(str(value or ""))
        if len(tok) >= 2 or "\u4e00" <= tok[:1] <= "\u9fff"
    }


def _dedup_memories(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        text = _memory_text(item)
        key = re.sub(r"\s+", " ", text.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _memory_text(item: dict[str, Any]) -> str:
    if isinstance(item, str):
        return item.strip()
    return str(item.get("val") or item.get("text") or "").strip()


_COMPACT_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def _compact_key(value: Any) -> str:
    return _COMPACT_RE.sub("", str(value or "").lower())


def _key_mentioned(
    candidate: Any, prompt_lower: str, prompt_tokens: set[str], compact_prompt: str
) -> bool:
    key = _norm_key(candidate)
    if not key:
        return False
    if key in prompt_tokens or key in prompt_lower:
        return True
    compact = _compact_key(key)
    return len(compact) >= 3 and compact in compact_prompt


def _entity_candidates_locked(engine: Any, tenant_id: str) -> list[str]:
    mem_rows = engine._conn.execute(
        "SELECT DISTINCT entity FROM memory WHERE tenant_id=? AND deleted=0"
        " AND valid_until IS NULL AND COALESCE(archived,0)=0"
        " AND COALESCE(entity,'')<>'' LIMIT 200",
        (tenant_id,),
    ).fetchall()
    kg_rows = engine._conn.execute(
        "SELECT canonical_key FROM kg_entities"
        " WHERE COALESCE(canonical_key,'')<>'' LIMIT 500"
    ).fetchall()
    return [str(row[0]) for row in mem_rows] + [str(row[0]) for row in kg_rows]


def _prompt_entity_seeds(
    engine: Any, tenant_id: str, query_text: str, entity_hint: str = ""
) -> set[str]:
    seeds: set[str] = set()
    hint = _norm_key(entity_hint)
    if hint:
        seeds.add(hint)
    if not query_text:
        return seeds
    prompt_lower = query_text.lower()
    prompt_tokens = {tok.lower() for tok in _WORD_RE.findall(query_text)}
    compact_prompt = _compact_key(query_text)
    try:
        with engine._lock:
            candidates = _entity_candidates_locked(engine, tenant_id)
    except Exception:  # noqa: BLE001 - hint inference is best effort
        candidates = []
    for candidate in candidates:
        if _key_mentioned(candidate, prompt_lower, prompt_tokens, compact_prompt):
            seeds.add(_norm_key(candidate))
    seeds.discard("")
    return seeds


def _entity_memory_hits(
    engine: Any,
    *,
    tenant_id: str,
    entity_seeds: set[str],
    acl_agent_id: str | None,
    team_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if not entity_seeds:
        return []
    seeds = sorted(entity_seeds)
    placeholders = ",".join("?" for _ in seeds)
    sql = (
        "SELECT m.* FROM memory m WHERE m.deleted=0 AND m.valid_until IS NULL"
        " AND COALESCE(m.archived,0)=0 AND m.tenant_id=?"
        f" AND m.entity IN ({placeholders})"
    )
    params: list[Any] = [tenant_id, *seeds]
    try:
        if engine.acl_mode == "enforce":
            policy = engine.agent_policy(str(acl_agent_id or ""))
            acl_sql, acl_params = engine._acl_predicate(policy, team_id)
            sql += f" AND ({acl_sql})"
            params = [*params, *acl_params]
        sql += " ORDER BY COALESCE(m.importance,0.5) DESC, m.updated_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 50)))
        with engine._lock:
            rows = engine._conn.execute(sql, params).fetchall()
    except Exception:  # noqa: BLE001 - entity recall is fail-open
        return []
    return [
        engine._row_to_item(row, score=0.9, score_breakdown={"entity_hint": 1.0})
        for row in rows
    ]


def _enrich_unbound_guardrail_rows_locked(
    engine: Any, tenant_id: str, base_rows: list[Any], query_text: str
) -> list[Any]:
    if not query_text:
        return list(base_rows)
    base_ids = {row["id"] for row in base_rows}
    prompt_lower = query_text.lower()
    prompt_tokens = {tok.lower() for tok in _WORD_RE.findall(query_text)}
    compact_prompt = _compact_key(query_text)
    all_rows = engine._query_active_guardrails_locked(
        tenant_id, scope="all", match_context=False
    )
    extra = []
    for row in all_rows:
        if row["id"] in base_ids:
            continue
        project_s = str(row["project"] or "").strip()
        entity_s = str(row["entity"] or "").strip()
        if not (project_s or entity_s):
            continue
        if (
            project_s
            and _key_mentioned(project_s, prompt_lower, prompt_tokens, compact_prompt)
        ) or (
            entity_s
            and _key_mentioned(entity_s, prompt_lower, prompt_tokens, compact_prompt)
        ):
            extra.append(row)
    return [*base_rows, *extra]


def _deterministic_rank(
    hits: list[dict[str, Any]], prompt: str, *, limit: int = 20
) -> list[dict[str, Any]]:
    query_tokens = _tokens(prompt)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, item in enumerate(_dedup_memories(hits)):
        base = float(item.get("score") or 0.0)
        tags = {
            str(t).strip().lower()
            for t in (item.get("tags") or [])
            if str(t).strip()
        }
        boost = 0.08 if tags & _FACT_BOOST_TAGS else 0.0
        try:
            importance = float(item.get("importance") or 0.5)
        except (TypeError, ValueError):
            importance = 0.5
        if importance >= 0.8:
            boost += 0.03
        if query_tokens:
            overlap = len(query_tokens & _tokens(_memory_text(item)))
            boost += min(0.05, 0.01 * overlap)
        scored.append((base + boost, index, item))
    scored.sort(key=lambda row: (-row[0], row[1]))

    # Light MMR diversity: penalize near-duplicate token overlap with selected.
    selected: list[dict[str, Any]] = []
    selected_tokens: list[set[str]] = []
    remaining = list(scored)
    while remaining and len(selected) < max(1, limit):
        best_pos = 0
        best_value = float("-inf")
        for pos, (score, _index, item) in enumerate(remaining):
            toks = _tokens(_memory_text(item))
            redundancy = 0.0
            for chosen in selected_tokens:
                if not chosen or not toks:
                    continue
                union = chosen | toks
                if union:
                    redundancy = max(redundancy, len(chosen & toks) / len(union))
            value = score - 0.05 * redundancy
            if value > best_value + 1e-12:
                best_value = value
                best_pos = pos
        _score, _idx, chosen_item = remaining.pop(best_pos)
        selected.append(chosen_item)
        selected_tokens.append(_tokens(_memory_text(chosen_item)))
    return selected


async def _call_rerank(
    *,
    base_url: str,
    api_key: str,
    model: str,
    query: str,
    documents: Sequence[str],
    timeout: float,
    transport: Any = None,
) -> list[int]:
    url = base_url.rstrip("/") + "/rerank"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + str(api_key)
    payload = {
        "model": model,
        "query": str(query or ""),
        "documents": list(documents),
        "top_n": len(documents),
    }
    client = await _get_rerank_client(transport)
    response = await client.post(url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    results = data.get("results") if isinstance(data, dict) else data
    if not isinstance(results, list) or not results:
        raise ValueError("reranker returned no results")
    ranked: list[tuple[float, int]] = []
    for row in results:
        if not isinstance(row, dict):
            continue
        try:
            idx = int(row.get("index"))
            score = float(row.get("relevance_score", row.get("score", 0.0)))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(documents):
            ranked.append((score, idx))
    if not ranked:
        raise ValueError("reranker results had no valid indices")
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    order: list[int] = []
    for _score, idx in ranked:
        if idx not in order:
            order.append(idx)
    for idx in range(len(documents)):
        if idx not in order:
            order.append(idx)
    return order


def _apply_order(
    memories: list[dict[str, Any]], order: list[int]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx in order:
        if 0 <= idx < len(memories) and memories[idx] not in out:
            out.append(memories[idx])
    for item in memories:
        if item not in out:
            out.append(item)
    return out


def _guardrail_line(g: dict[str, Any]) -> str:
    line = f"Guardrail[{g.get('severity') or 'hard'}]: {g.get('rule') or ''}"
    if g.get("entity"):
        line += f" @{g['entity']}"
    if g.get("evidence_ref"):
        line += f" [{g['evidence_ref']}]"
    return line.strip()


def _memory_line(item: dict[str, Any]) -> str:
    text = _memory_text(item)
    tag = ""
    if item.get("entity") and item.get("attr"):
        tag = f" ({item['entity']}.{item['attr']})"
    line = f"Memory{tag}: {text}"
    source = str(item.get("source_ref") or "").strip()
    if source:
        line += f" [{source}]"
    return line.strip()


def _edge_line(edge: dict[str, Any]) -> str:
    src = edge.get("src_entity") or edge.get("src") or ""
    dst = edge.get("dst_entity") or edge.get("dst") or ""
    rel = edge.get("relation") or "relates_to"
    fact = str(edge.get("fact") or "").strip()
    if src and dst:
        line = f"Edge: {src} --{rel}--> {dst}"
    else:
        line = f"Edge: {fact or json_safe(edge)}"
    if fact and fact not in line:
        line += ": " + fact
    source = str(edge.get("source_ref") or "").strip()
    if source:
        line += f" [{source}]"
    return line.strip()


def json_safe(value: Any) -> str:
    try:
        import json

        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:  # noqa: BLE001
        return str(value)


def _pack_text(
    guardrails: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    max_lines: int,
    max_chars: int,
) -> str:
    lines: list[str] = []
    # Guardrails are always pinned first and never dropped/truncated.
    for g in guardrails:
        line = _guardrail_line(g)
        if line:
            lines.append(line)
    total = len("\n".join(lines))

    def add_budget_line(text: str) -> bool:
        nonlocal total
        if len(lines) >= max_lines:
            return False
        line = str(text or "").strip()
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

    for item in memories:
        if not add_budget_line(_memory_line(item)):
            break
    for edge in edges:
        if not add_budget_line(_edge_line(edge)):
            break
    return "\n".join(lines)


async def compile_context(
    engine: Any,
    *,
    tenant_id: str,
    embedder: Any = None,
    cwd: str = "",
    project_id: str = "",
    entity: str = "",
    agent_id: str = "",
    prompt: str = "",
    max_lines: int = 8,
    max_chars: int = 900,
    max_items: int | None = None,
    dry_run: bool = True,
    rerank_base_url: str = "",
    rerank_api_key: str = "",
    rerank_model: str = "BAAI/bge-reranker-v2-m3",
    rerank_timeout_ms: int = 1000,
    rerank_transport: Any = None,
    embed_timeout_ms: int = 1500,
    max_total_ms: int = 2000,
    breaker: RerankCircuitBreaker | None = None,
    team_id: str = "",
    acl_agent_id: str | None = None,
) -> dict[str, Any]:
    """Compile a compact, guardrail-first context pack under a 2.1s budget."""
    started = time.monotonic()
    deadline = started + max(0.2, min(2.09, float(max_total_ms) / 1000.0))
    max_lines = max(1, min(int(max_lines or 8), 50))
    max_chars = max(80, min(int(max_chars or 900), 8000))
    breaker = (
        breaker
        if breaker is not None
        else _breaker_for(f"{rerank_base_url}|{rerank_model}")
    )
    stage_ms: dict[str, int] = {}
    degraded: list[str] = []

    def mark(stage: str, since: float) -> None:
        stage_ms[stage] = int(round((time.monotonic() - since) * 1000))

    def stages_out() -> list[dict[str, Any]]:
        return [
            {"stage": name, "latency_ms": int(value)}
            for name, value in stage_ms.items()
        ]

    def elapsed_ms() -> int:
        return int(round((time.monotonic() - started) * 1000))

    prompt_text = str(prompt or "").strip()
    project_hint = str(project_id or "").strip()
    entity_hint = str(entity or "").strip()
    guardrails: list[dict[str, Any]] = []
    memories: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    resolved: dict[str, Any] = {}
    project_r = project_hint
    entity_r = _norm_key(entity_hint)

    try:
        # 1) scope filter + binding resolution
        t_stage = time.monotonic()
        try:
            with engine._lock:
                project_r, entity_r, resolved = engine._resolve_scope_binding_locked(
                    project_hint, entity_hint, cwd
                )
        except Exception:  # noqa: BLE001 - resolution is best-effort
            resolved = {"matched": False, "basis": ""}
        if not project_r:
            project_r = project_hint
        if not entity_r and project_r:
            entity_r = _norm_key(project_r)
        if not resolved.get("matched") and project_r:
            resolved = dict(resolved or {})
            resolved.setdefault("matched", False)
            resolved.setdefault("basis", "hint" if project_hint else "none")
        mark("resolve", t_stage)

        # 2) guardrails: active + globally/project/entity scoped, pinned first
        query_text = prompt_text or project_r or entity_r
        t_stage = time.monotonic()
        try:
            with engine._lock:
                rows = engine._query_active_guardrails_locked(
                    tenant_id, project=project_r, entity=entity_r, match_context=True
                )
                if not project_r and not entity_r and query_text:
                    rows = _enrich_unbound_guardrail_rows_locked(
                        engine, tenant_id, rows, query_text
                    )
                merged: dict[str, Any] = {}
                for row in rows:
                    merged[row["id"]] = row
                rows = sorted(
                    merged.values(),
                    key=lambda r: (
                        0
                        if str(r["severity"] or "hard").strip().lower() == "hard"
                        else 1
                        if str(r["severity"] or "soft").strip().lower() == "soft"
                        else 2
                    ),
                )
                guardrails = [engine._guardrail_to_dict(r) for r in rows]
                if not dry_run:
                    now_s = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
                    for r in rows:
                        engine._conn.execute(
                            "UPDATE guardrails SET hit_count=COALESCE(hit_count,0)+1,"
                            " last_hit_at=?, updated_at=? WHERE id=?",
                            (now_s, now_s, r["id"]),
                        )
        except Exception as exc:  # noqa: BLE001 - never fail the pack on guardrails
            degraded.append("guardrails_error")
            logger.warning("compiler guardrails failed: %s", exc)
        mark("guardrails", t_stage)

        # 3) BM25 + optional fast embedding + 1-hop KG recall
        query_vector: list[float] = []
        t_stage = time.monotonic()
        if embedder is not None and getattr(embedder, "available", False) and query_text:
            embed_budget = max(
                0.01,
                min(
                    float(embed_timeout_ms) / 1000.0,
                    deadline - time.monotonic() - 0.05,
                ),
            )
            try:
                query_vector = await asyncio.wait_for(
                    embedder.embed_one(query_text), timeout=embed_budget
                )
            except asyncio.TimeoutError:
                query_vector = []
                degraded.append("embed_timeout")
            except Exception as exc:  # noqa: BLE001 - embedding is optional
                query_vector = []
                degraded.append("embed_error")
                logger.warning("compiler embedding failed (fail-open): %s", exc)
        mark("embed", t_stage)

        t_stage = time.monotonic()
        bound = bool(project_r or entity_hint)
        entity_seeds: set[str] = {_norm_key(entity_hint)} if entity_hint else set()
        if bound:
            try:
                detailed = await asyncio.to_thread(
                    engine.search_detailed,
                    tenant_id=tenant_id,
                    project_id=project_r,
                    agent_id=agent_id or "",
                    scope="agent",
                    query=query_text,
                    limit=20,
                    query_vector=query_vector,
                    mutate=not dry_run,
                    team_id=team_id,
                    acl_agent_id=acl_agent_id,
                )
                memories = _dedup_memories(list(detailed.get("hits") or []))
            except Exception as exc:  # noqa: BLE001 - recall failure is fail-open
                memories = []
                degraded.append("recall_error")
                logger.warning("compiler recall failed: %s", exc)
        elif query_text:
            # Unbound cwd/project: still recall global + hinted entity memories,
            # while never pulling default-project noise.
            try:
                detailed = await asyncio.to_thread(
                    engine.search_detailed,
                    tenant_id=tenant_id,
                    project_id="",
                    agent_id="",
                    scope="global",
                    query=query_text,
                    limit=20,
                    query_vector=query_vector,
                    mutate=not dry_run,
                    team_id=team_id,
                    acl_agent_id=acl_agent_id,
                )
                memories = _dedup_memories(list(detailed.get("hits") or []))
            except Exception as exc:  # noqa: BLE001 - recall failure is fail-open
                memories = []
                degraded.append("recall_error")
                logger.warning("compiler recall failed: %s", exc)
            try:
                entity_seeds |= await asyncio.to_thread(
                    _prompt_entity_seeds, engine, tenant_id, query_text, entity_hint
                )
            except Exception:  # noqa: BLE001 - hint inference is best effort
                pass
        if entity_seeds:
            try:
                extra = await asyncio.to_thread(
                    _entity_memory_hits,
                    engine,
                    tenant_id=tenant_id,
                    entity_seeds=entity_seeds,
                    acl_agent_id=acl_agent_id,
                    team_id=team_id,
                )
                memories = _dedup_memories([*memories, *extra])
            except Exception:  # noqa: BLE001 - entity recall is fail-open
                degraded.append("entity_recall_error")
        mark("recall", t_stage)

        t_stage = time.monotonic()
        if time.monotonic() < deadline - 0.05:
            seeds = {_norm_key(entity_r), _norm_key(project_r)} | set(entity_seeds)
            for item in memories[:5]:
                ent = _norm_key(item.get("entity") or "")
                if ent:
                    seeds.add(ent)
            seeds.discard("")
            if seeds:
                try:
                    with engine._lock:
                        placeholders = ",".join("?" for _ in seeds)
                        seed_list = sorted(seeds)
                        rows = engine._conn.execute(
                            "SELECT rowid, * FROM kg_edges WHERE tenant_id=?"
                            " AND valid_until IS NULL AND"
                            f" (src_entity IN ({placeholders}) OR dst_entity IN ({placeholders}))"
                            " ORDER BY COALESCE(weight,1.0) DESC, rowid LIMIT 10",
                            [tenant_id, *seed_list, *seed_list],
                        ).fetchall()
                    edges = [engine._kg_edge_to_dict(r) for r in rows]
                except Exception:  # noqa: BLE001 - KG recall is best-effort
                    edges = []
                    degraded.append("kg_error")
        mark("kg", t_stage)

        # 4) deterministic pre-rank + MMR diversity
        t_stage = time.monotonic()
        memories = _deterministic_rank(memories, query_text)
        mark("rank", t_stage)

        # 5) optional Stage-2 reranker (reorder only, hard timeout, fail-open)
        t_stage = time.monotonic()
        rerank_used = False
        rerank_status = "disabled" if not rerank_base_url else "skipped"
        if memories and rerank_base_url:
            remaining = deadline - time.monotonic()
            if not breaker.allow():
                rerank_status = "circuit_open"
                degraded.append("rerank_circuit_open")
            elif remaining <= 0.05:
                rerank_status = "deadline_exceeded"
                degraded.append("rerank_deadline_exceeded")
            else:
                timeout = max(0.02, min(float(rerank_timeout_ms) / 1000.0, remaining))
                docs = [_memory_text(item) for item in memories]
                try:
                    order = await asyncio.wait_for(
                        _call_rerank(
                            base_url=rerank_base_url,
                            api_key=rerank_api_key,
                            model=rerank_model,
                            query=query_text,
                            documents=docs,
                            timeout=timeout,
                            transport=rerank_transport,
                        ),
                        timeout=timeout + 0.02,
                    )
                    memories = _apply_order(memories, order)
                    rerank_used = True
                    rerank_status = "ok"
                    breaker.record_success()
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    rerank_status = "timeout"
                    degraded.append("rerank_timeout")
                    breaker.record_failure()
                except Exception as exc:  # noqa: BLE001 - fail-open to deterministic order
                    rerank_status = "error"
                    degraded.append("rerank_error")
                    breaker.record_failure()
                    logger.warning("compiler rerank failed (fail-open): %s", exc)
        mark("rerank", t_stage)

        if max_items is not None:
            memories = memories[: max(0, int(max_items))]

        # 6) compact pack_text (guardrails first, memories next, edges last)
        t_stage = time.monotonic()
        pack_text = _pack_text(
            guardrails, memories, edges, max_lines=max_lines, max_chars=max_chars
        )
        mark("pack", t_stage)
    except Exception as exc:  # noqa: BLE001 - compiler must always return a pack
        logger.warning("compiler fatal fail-open: %s", exc)
        pack_text = _pack_text(
            guardrails, [], [], max_lines=max_lines, max_chars=max_chars
        )
        degraded.append(f"compile_error:{exc.__class__.__name__}")
        mark("pack", started)
        memories = []
        edges = []
        rerank_used = False
        rerank_status = "skipped"
        mode = "fallback"
        items: list[dict[str, Any]] = []
        for g in guardrails:
            items.append({"type": "guardrail", "text": _guardrail_line(g), "raw": g})
        return {
            "ok": True,
            "tenant_id": tenant_id,
            "project": project_r,
            "entity": entity_r,
            "cwd": str(cwd or ""),
            "resolved": resolved,
            "mode": mode,
            "mode_compile": mode,
            "guardrails": guardrails,
            "memories": memories,
            "edges": edges,
            "items": items,
            "pack_text": pack_text,
            "counts": {
                "guardrails": len(guardrails),
                "memories": 0,
                "edges": 0,
                "pack_lines": len(pack_text.splitlines()),
                "pack_chars": len(pack_text),
            },
            "rerank_used": rerank_used,
            "rerank_status": rerank_status,
            "fallback_reason": ";".join(dict.fromkeys(degraded)),
            "latency_ms": elapsed_ms(),
            "stage_latency_ms": stage_ms,
            "latency_ms_by_stage": dict(stage_ms),
            "stages": stages_out(),
            "dry_run": bool(dry_run),
        }

    items = []
    for g in guardrails:
        items.append({"type": "guardrail", "text": _guardrail_line(g), "raw": g})
    for m in memories:
        items.append({"type": "memory", "text": _memory_line(m), "raw": m})
    for e in edges:
        items.append({"type": "edge", "text": _edge_line(e), "raw": e})
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "project": project_r,
        "entity": entity_r,
        "cwd": str(cwd or ""),
        "resolved": resolved,
        "mode": "compiled",
        "mode_compile": "compiled",
        "guardrails": guardrails,
        "memories": memories,
        "edges": edges,
        "items": items,
        "pack_text": pack_text,
        "counts": {
            "guardrails": len(guardrails),
            "memories": len(memories),
            "edges": len(edges),
            "pack_lines": len(pack_text.splitlines()),
            "pack_chars": len(pack_text),
        },
        "rerank_used": rerank_used,
        "rerank_status": rerank_status,
        "fallback_reason": ";".join(dict.fromkeys(degraded)),
        "latency_ms": elapsed_ms(),
        "stage_latency_ms": stage_ms,
        "latency_ms_by_stage": dict(stage_ms),
        "stages": stages_out(),
        "dry_run": bool(dry_run),
    }
