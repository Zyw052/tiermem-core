[简体中文](./README.md) | [中文镜像](./README_CN.md) | [English](./README.en.md)

# TierMem Core

[![CI](https://github.com/Zyw052/tiermem-core/actions/workflows/ci.yml/badge.svg)](https://github.com/Zyw052/tiermem-core/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-186%20passed-brightgreen.svg)](#tests)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20No--Claude-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-http%20%2B%20stdio-6f42c1.svg)](#mcp-tools)

> A standalone, cross-agent shared long-term memory hub for AI agents: one SQLite file delivers hybrid retrieval, a knowledge graph, Option C dual-layer memory, MCP, REST API and a zero-build embedded Web UI. Licensed **MIT + No-Claude Exception** (`LicenseRef-MIT-No-Claude`), explicitly prohibiting Anthropic / Claude Code integration or reuse.

<sub>Note: unrelated to the academic TierMem project by FreedomIntelligence; this is a deployable engineering implementation for shared memory across multiple agents.</sub>

```bash
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --transport stdio
```

TierMem Core is an open-source long-term memory service you can run on your own. It does not depend on an external vector database, PostgreSQL, Redis, Milvus, numpy or a frontend build chain. It runs as a single Python process by default so multiple agents can share the same long-term memory over MCP or HTTP. **Zero paid API keys**: SQLite + FTS5 (CJK-aware) + knowledge graph + guardrails work out of the box; Embeddings, Reranker and LLM helpers are optional and fail open to the deterministic path.

## Web UI Preview

![TierMem Web Console overview](./docs/assets/web-console-overview.png)

| Memories | Guardrails |
| --- | --- |
| ![TierMem memories view](./docs/assets/web-console-memories.png) | ![TierMem guardrails view](./docs/assets/web-console-guardrails.png) |

<sub>Captured from a local demo instance seeded by `scripts/seed_demo.py` with fictional data only — no real credentials or private data.</sub>

## Highlights

- **Cross-agent shared memory**: `global` / `project` / `agent` scopes; wider scopes stay visible to narrower callers, and multiple clients (MCP stdio, Streamable HTTP, SSE and REST) share one store.
- **Single-file SQLite**: defaults to `data/tiermem.db` in WAL mode; FTS5/BM25 lexical search with CJK character segmentation; no external vector database.
- **Optional semantic retrieval**: OpenAI-compatible Embeddings (default model `BAAI/bge-m3`, stored as float32 BLOBs, pure-Python cosine) and an optional Reranker (default `BAAI/bge-reranker-v2-m3`).
- **Knowledge graph**: bi-temporal directed facts (`kg_entities` + `kg_edges`, `valid_from` / `valid_until`), entity impact analysis and 1-hop graph-boosted recall.
- **Guardrails first**: `global` / `project` / `entity` scoped guardrails are always pinned first and never truncated when compiling context; unbound project/cwd calls still recall global and hinted entity memories while keeping relevant guardrails.
- **Option C dual-layer memory**:
  - **Layer 1 Write Gate** (`POST /api/write-gate`, or `gate=true` on `remember` / `ingest_turn`): deterministic rules first, optional LLM refinement; returns `accept` / `candidate` / `reject`; secrets and credentials are never sent to external models.
  - **Layer 2 Context Compile** (`POST /api/context/compile`): pinned guardrails → BM25 + Vector + KG → deterministic rank + MMR → optional Reranker with hard timeout and circuit breaker; typically ~1.2s with a 2.1s hard budget and fail-open fallback.
- **Auditable governance (glass-box)**: `revision`, `evidence_refs`, `memory_evidence`, candidate review queue, `audit_log`, `mutation_log`, bi-temporal soft-supersede, with writes, mutations and candidate reviews fully inspectable (glass-box auditability), plus `shadow` / `enforce` / `off` ACL modes and agent loadouts.
- **Engineer-friendly**: MCP stdio / Streamable HTTP / SSE, Docker (cloud `PORT` aware), CNB cloud-native one-click trial, optional N-turn LLM consolidator, zero-LLM maintenance preview and skill drafts, `VACUUM INTO` online backup, controlled archival GC (never hard-deletes), and an embedded Chinese Web console.
- **Verified**: 186 automated tests, fully isolated (temporary SQLite, ASGI/local loopback uvicorn, real stdio subprocess, HTTP MockTransport; no external gateway or model callbacks), including end-to-end CLI tests for `tiermem init` and `tiermem pack`.
- **Official multi-platform compatibility (no Claude Code)**: OpenCode, DeepSeek Harness (dsh), CommandCode CLI, CodeBuddy Intl CLI, Codex CLI and generic headless orchestrators; one `tiermem init <platform>` prints a ready-to-use MCP config plus minimal bridge rules.

## Architecture Overview

```mermaid
flowchart TB
  subgraph Agents["Coding agents (no Claude Code)"]
    OC["OpenCode"]
    DSH["DeepSeek Harness (dsh)"]
    CMD["CommandCode CLI"]
    CB["CodeBuddy Intl CLI"]
    CX["Codex CLI"]
    HL["Headless orchestrators"]
  end
  Agents -->|"MCP stdio / Streamable HTTP / REST"| AUTH["Protocol + auth<br/>tenant · project · agent"]
  AUTH --> GATE{"Pre-action guardrail_check"}
  GATE -->|"guardrail hit"| STOP["Block / escalate"]
  GATE -->|"pass"| ACT["Execute action / write"]
  ACT --> DB[("Single-Writer<br/>SQLite WAL")]
  DB --> RET["Hybrid retrieval<br/>FTS5/BM25 + optional vector<br/>time decay + 1-hop KG"]
  RET --> COMP["compiler.py<br/>MEMORY PACK compile ≤10 lines"]
  DB --> READERS["All-Reader workers<br/>minimal scoped rules/pitfalls"]
  DB --> MASTER["Master agent<br/>global + project context"]
  READERS --> COMP
  MASTER --> COMP
  COMP --> PACK["MEMORY PACK<br/>guardrails → memories → edges"]
  PACK --> Agents
```

### Four-layer design

1. **Hybrid retrieval layer**: SQLite FTS5/BM25 (CJK-aware) + optional vectors + time decay + 1-hop knowledge graph; single file, zero external dependencies, fail-open when Embedding / Reranker are unavailable.
2. **MEMORY PACK compiler layer**: `compiler.py` compresses retrieval into a **≤10 line** context pack; guardrails are always pinned first and never truncated, the rest is deterministically ranked and MMR-deduplicated under a 2.1s hard budget with fail-open fallback.
3. **Single-Writer / All-Reader isolation layer**: SQLite WAL serializes writes through one writer, eliminating multi-agent write conflicts; readers (workers) receive only their `agent` / `project` scoped rules and pitfalls, while the master agent loads global context, preventing worker context bloat.
4. **Pre-action guardrail gate**: run `guardrail_check` before any state-changing tool call or command; a `global` / `project` / `entity` guardrail hit blocks or escalates, with hit counters and audit logs.

### Four core pain points solved

| Pain point | TierMem answer |
|---|---|
| Cross-session amnesia | One SQLite long-term store + `recall` / `remember`; memory survives new sessions and different CLIs |
| Duplicated AGENTS.md / rules maintenance per CLI | Keep rules once; `tiermem init <platform>` emits per-client MCP snippets and minimal bridge rules |
| Worker context bloat and repeated pitfalls | `tiermem pack` returns a ≤10 line MEMORY PACK; workers only see `agent`-scoped rules/pitfalls, global context stays with the master |
| Multi-agent memory write conflicts | Single-Writer (WAL) + dedupe + bi-temporal soft-supersede; history is preserved and concurrent writes never clobber each other |

### Multi-platform integration (explicitly excluding Claude Code)

TierMem officially targets these non-Claude coding agents; `tiermem init` only prints config and never edits your user configuration:

| Platform | Command | Config file | Rules file |
|---|---|---|---|
| OpenCode | `tiermem init opencode` | `opencode.json` / `~/.config/opencode/opencode.json` | `AGENTS.md` |
| DeepSeek Harness (dsh) | `tiermem init dsh` | `~/.dsh/cordis.patch.yml` | `AGENTS.md` |
| CommandCode CLI | `tiermem init commandcode` | `~/.commandcode/mcp.json` | `AGENTS.md` |
| CodeBuddy Intl CLI | `tiermem init codebuddy` | `~/.codebuddy.json` / `./.mcp.json` | `CODEBUDDY.md` |
| Codex CLI (ChatGPT Code) | `tiermem init codex` | `~/.codex/config.toml` | `AGENTS.md` |

```bash
# Local stdio (default): uvx-launched MCP snippet
tiermem init opencode
tiermem init dsh
tiermem init codex --transport http --url https://mem.example.com/mcp

# Emit every platform / list supported platforms
tiermem init --all
tiermem init --list
```

Copy-paste templates live in [`docs/integrations/`](./docs/integrations/) ([index](./docs/integrations/README.md)). `tiermem init claude` / `claude-code` exits non-zero with the No-Claude License notice.

### Generate a ≤10 line MEMORY PACK

```bash
# Local database: pure pack_text on stdout, ready to pipe into a headless worker prompt
tiermem pack --project demo --query "deployment constraints" --agent worker \
  --max-items 12 --max-lines 10 --max-chars 1200

# Remote service: --url accepts a server root, /mcp URL or full /api/context/compile
tiermem pack --url https://mem.example.com --token "$TIERMEM_TOKEN" \
  --project demo --query "release checklist"
```

- stdout contains only the pack text (guardrails → memories → edges); empty results print nothing.
- `--max-lines` defaults to 10, `--max-chars` to 1200, `--max-items` to 12, enforced by the compiler budget.

## 30-Second Quickstart

### Zero Paid API Keys, One-Command Startup

The default setup only needs SQLite + FTS5 + KG. No paid API key, env file or external database is required:

```bash
# Run immediately from GitHub with uvx (no clone or manual virtualenv)
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --host 127.0.0.1 --port 8765

# After PyPI release (package pending release):
# uvx --from tiermem-core tiermem-mcp --host 127.0.0.1 --port 8765
# uvx --from tiermem-core tiermem --host 127.0.0.1 --port 8765

# Local MCP stdio mode (SQLite persists on the local machine)
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --transport stdio
```

Open `http://127.0.0.1:8765/` for the embedded console; `GET /healthz` is the public health probe.

### 1. Environment Template (All Optional)

Save the following as a local `tiermem.env` file (`chmod 600`, never commit it; the repo `.gitignore` ignores `tiermem.env*`). You can also start without any env file; Embedding / Reranker / LLM are optional enhancements. All paths and domains are generic placeholders; replace them for your environment.

```bash
# tiermem.env -- local only, mode 600
TIERMEM_HOST=127.0.0.1
TIERMEM_PORT=8765
# Static bearer token map: token:tenant[:project[:agent[:user[:team]]]], comma-separated
TIERMEM_TOKENS=change-me-to-a-long-random-token:default:default:default

# Optional: OpenAI-compatible Embedding endpoint (works fully offline without it: SQLite + FTS5 + KG)
# TIERMEM_EMBED_BASE_URL=https://embed.example.com/v1
# TIERMEM_EMBED_MODEL=BAAI/bge-m3
# TIERMEM_EMBED_DIM=1024
# TIERMEM_EMBED_API_KEY=change-me

# Optional: Reranker endpoint
# TIERMEM_RERANK_BASE_URL=https://rerank.example.com/v1
# TIERMEM_RERANK_MODEL=BAAI/bge-reranker-v2-m3
# TIERMEM_RERANK_TIMEOUT_MS=1000

# Optional: N-turn LLM consolidator
# TIERMEM_LLM_BASE_URL=https://llm.example.com/v1
# TIERMEM_LLM_MODEL=your-model
# TIERMEM_LLM_API_KEY=change-me
# TIERMEM_CONSOLIDATE_ENABLED=false
# TIERMEM_CONSOLIDATE_EVERY_N_TURNS=25

# Optional: embedded Web UI session auth
# TIERMEM_WEB_USERNAME=admin
# TIERMEM_WEB_PASSWORD=change-me
# TIERMEM_WEB_AUTH_SECRET=change-me-to-a-long-random-secret
```

The data directory defaults to `./data/` in a writable source checkout (root contains `pyproject.toml` and `src/tiermem/__init__.py`) for compatibility; when installed via `pip`/wheel outside a checkout it automatically falls back to the OS standard user data directory (Linux: `$XDG_DATA_HOME/tiermem` or `~/.local/share/tiermem`; macOS: `~/Library/Application Support/tiermem`; Windows: `%LOCALAPPDATA%/tiermem`) and is created automatically. The database defaults to `<data>/tiermem.db` (override with `TIERMEM_DATA_DIR` / `TIERMEM_DB_PATH`).

### 2. Run Locally

```bash
git clone https://github.com/Zyw052/tiermem-core.git
cd tiermem-core
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"

# HTTP mode serves /mcp (Streamable HTTP), /sse, REST API and Web UI
.venv/bin/tiermem-mcp --host 127.0.0.1 --port 8765
# Alternative: .venv/bin/tiermem --host 127.0.0.1 --port 8765
# Alternative: .venv/bin/uvicorn tiermem.server:app --host 0.0.0.0 --port 8765

# Local MCP stdio mode (no HTTP port)
.venv/bin/tiermem-mcp --transport stdio
```

In HTTP mode open `http://127.0.0.1:8765/` for the embedded console; `GET /healthz` is the public health probe. `--transport stdio` serves MCP over stdin/stdout and persists queries and writes to local SQLite.

### 3. Optional: CNB.cool Cloud-Native One-Click Trial

The repository ships `.cnb.yml` (`$: vscode:` cloud-native workspace) and `scripts/seed_demo.py`: starting the CNB workspace installs TierMem, seeds fictional generic developer demo data and starts `http://127.0.0.1:8765/` for the Web UI and MCP trial. You can preview the demo data locally:

```bash
.venv/bin/python scripts/seed_demo.py
```

### 4. Optional: systemd Deployment (Generic Example)

```ini
[Unit]
Description=TierMem Core MCP Memory Hub
After=network.target

[Service]
User=tiermem
Group=tiermem
WorkingDirectory=/opt/tiermem-core
EnvironmentFile=/opt/tiermem-core/tiermem.env
ExecStart=/opt/tiermem-core/.venv/bin/tiermem-mcp --host 127.0.0.1 --port 8765
Restart=on-failure
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/opt/tiermem-core/data
UMask=0077

[Install]
WantedBy=multi-user.target
```

For public access, put it behind an HTTPS reverse proxy, for example exposing `https://mem.example.com/mcp`, and always require `Authorization: Bearer <token>`.

### 5. Optional: Docker Deployment (Generic Example)

```bash
# Recommended: docker-compose.yml + .env.example (mounts ./data:/data)
cp .env.example .env
docker compose up -d --build

# Or run the image directly
docker build -t tiermem-core .
docker run -d --name tiermem-core \
  -p 127.0.0.1:8765:8765 \
  -v tiermem-data:/data \
  -e TIERMEM_TOKENS=change-me-to-a-long-random-token:default:default:default \
  tiermem-core
curl -fsS http://127.0.0.1:8765/healthz
```

- The image sets `TIERMEM_DATA_DIR=/data`, `TIERMEM_HOST=0.0.0.0` and `TIERMEM_PORT=8765`; a platform-injected `PORT` or explicit `TIERMEM_PORT` still overrides the port (preserving existing 8421 or custom deployments).
- The image no longer hardcodes `TIERMEM_ALLOW_LOCALHOST=false` (which locked out first-run users); if explicitly set to `false`, local anonymous trust is strictly disabled and Bearer Tokens are required.
- On first start without `TIERMEM_TOKENS` or complete `TIERMEM_WEB_*`, startup logs print clear security guidance so users do not hit a silent `401`; configure credentials via `.env.example`.
- Single-worker requirement: SQLite's single connection plus in-process locks, rate limiting and circuit breakers require exactly one HTTP worker per database; `--workers > 1` or `WEB_CONCURRENCY > 1` fails fast with an actionable error before startup. Never run multiple replicas against the same database.
- Mount `/data` for persistence; Embedding / Reranker / LLM are optional enhancements.

## Connect an MCP Client

### Streamable HTTP / SSE

Minimal `mcp_config.json` example (replace with your HTTPS endpoint for remote deployments):

```json
{
  "mcpServers": {
    "tiermem": {
      "type": "streamable-http",
      "url": "https://mem.example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${TIERMEM_TOKEN}"
      }
    }
  }
}
```

- For local direct access use `"url": "http://127.0.0.1:8765/mcp"`.
- Legacy SSE clients can use `"type": "sse"` with the `/sse` endpoint.
- Only `/healthz`, `/login` and `/api/web-auth/*` are public; `/mcp`, `/sse` and `/messages/` require a Bearer Token for remote or proxied access.

### Local STDIO (Including ModelScope MCP Plaza Config)

Local clients can launch TierMem over stdio; the SQLite file persists locally:

```json
{
  "mcpServers": {
    "tiermem": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Zyw052/tiermem-core.git", "tiermem-mcp", "--transport", "stdio"],
      "env": {
        "TIERMEM_DB_PATH": "/absolute/path/to/tiermem.db"
      }
    }
  }
}
```

After the PyPI release, switch `args` to `["--from", "tiermem-core", "tiermem-mcp", "--transport", "stdio"]` (PyPI package pending release).

**ModelScope MCP Plaza notes**:

- The “quick create from GitHub” flow parses a STDIO config block from the root `README.md`; after PyPI release the concise form `{"command":"uvx","args":["--from","tiermem-core","tiermem-mcp","--transport","stdio"]}` is recommended (JSON must not contain comments).
- ModelScope Hosted runs on Alibaba Cloud Function Compute (stateless serverless instances), so **local SQLite files are not guaranteed to persist** across cold starts or replicas. Use TierMem as **local-only** STDIO, or reverse-proxy a self-hosted persistent backend over StreamableHTTP:

```json
{
  "mcpServers": {
    "tiermem": {
      "type": "streamable_http",
      "url": "https://mem.example.com/mcp",
      "headers": {
        "Authorization": "Bearer <YOUR_TOKEN>"
      }
    }
  }
}
```

## Comparison with Similar Tools

| Dimension | TierMem Core | Mem0 | Zep | Letta | Local Markdown |
|---|---|---|---|---|---|
| Runtime | Single process + single SQLite file, built-in MCP/REST/Web UI | Memory library or hosted service | Dedicated memory server | Full agent runtime/server | Local text files |
| External dependencies | None (FTS5 built into SQLite; vectors/LLM optional) | Typically a vector store or hosted models | Typically server and persistent storage | Typically server and persistent storage | None |
| Retrieval and governance | BM25 + optional vector + KG + guardrails + candidate review + audit | Focused on memory extraction and retrieval | Focused on temporal dialogue memory and graph retrieval | Focused on agent state and memory | Manual or external tooling |
| Data location | Local single file by default | Depends on deployment | Depends on deployment | Depends on deployment | Local |
| Best for | Shared auditable long-term memory across agents, light deployment | Embedded app memory | Temporal dialogue memory | Full agent platforms | Light notes/prompts |

> This is a structural comparison as of 2026-12; see each project's official documentation for current capabilities and deployment options.

## Core Concepts

- **Scopes**: `global` (whole tenant), `project` (same project), `agent` (same project + agent). Wider scopes are always visible to narrower callers.
- **Bi-temporal and atomic slots**: writes with `supersedes_id` or `entity` + `attr` + `val` soft-supersede active rows by setting `valid_until`, preserving full history; an empty `source_ref` sets `meta.orphan_source=true`.
- **Provenance and review**: memories carry `revision` and `evidence_refs`, with evidence rows in `memory_evidence`. `propose_memory` only creates a `pending` row in `memory_candidates`; `review_candidate` promotes it to live memory on approval.
- **Audit and mutation logs**: write paths append to `audit_log`; bi-temporal changes and GC actions append to `mutation_log`.
- **ACL and loadouts**: `TIERMEM_V3_ACL_MODE=shadow|enforce|off`; `enforce` applies SQL-level ACL predicates before FTS/LIKE ranking, and unknown agents fail closed. `tiermem-seed-policies` fills in generic `global` / `project` / `agent` scopes and `cto` / `assistant` / `worker` / `reader` presets.
- **Fail-open**: if Embeddings, Reranker, Write Gate LLM or consolidator LLM are missing, failing or slow, the service degrades to the deterministic path without blocking the main flow.

## MCP Tools

The server registers 13 MCP tools (available on `/mcp` Streamable HTTP, the legacy `/sse` endpoints, and `--transport stdio`):

| Tool | Parameters (with defaults) | Description |
|---|---|---|
| `remember` | `text, scope="", project="", agent="", user_id="", tags="", meta=None, related_to="", dedupe_key="", dedupe=True, importance=None, ttl_days=None, supersedes_id=None, entity="", attr="", val="", source_ref="", evidence_refs=None, gate=False` | Write or upsert one long-term memory; same-scope dedupe by `dedupe_key`, content hash and near-exact content; `gate=true` runs the Layer 1 Write Gate first. |
| `recall` | `query, scope="", project="", agent="", limit=6, user_id="", include_historical=False` | FTS5/BM25 + time decay + optional vector and 1-hop KG search; returns `score_breakdown`, `filtered_out`, `budget`, `acl`. |
| `forget` | `record_id="", scope="", project="", agent="", confirm=False` | Delete one record or erase by range (requires `confirm=true` when no range is specified). |
| `profile` | `project="", agent=""` | Return identity, memory stats, search modes, embedding description and scope list. |
| `list` | `scope="", project="", agent="", limit=20, offset=0, query="", since=0.0, include_historical=False` | List memories visible to the caller, newest first. |
| `ingest_turn` | `text, role="user", scope="", project="", agent="", user_id="", meta=None, gate=False` | Buffer one conversation turn; triggers background consolidation at `TIERMEM_CONSOLIDATE_EVERY_N_TURNS` when enabled. |
| `propose_memory` | `text, scope="", project="", agent="", user_id="", tags="", meta=None, dedupe_key="", evidence_refs=None, reason=""` | Writes only to `memory_candidates` (`pending`), never to live memories. Controlled by `TIERMEM_V3_REVIEW_QUEUE` (enabled by default). |
| `list_candidates` | `status="pending", scope="", project="", agent="", limit=20, offset=0` | List candidates filtered by status and scope. |
| `review_candidate` | `candidate_id, decision, reason="", expected_version=None, reviewer=""` | Approve or reject a candidate; supports optimistic locking via `expected_version`; approval writes live memory, evidence rows and audit entries. |
| `note_fact` | `src, relation, dst, fact, source_ref="", confidence=0.8, src_kind="unknown", dst_kind="unknown"` | Record a bi-temporal directed fact triple; an existing active triple is soft-superseded via `valid_until`. |
| `kg_impact` | `entity, depth=1` | Return the 1–2 hop impact subgraph, inbound/outbound edge counts and source refs. |
| `add_guardrail` | `rule, scope="", entity="", severity="hard", evidence_ref="", project=""` | Add a guardrail; when `scope` is omitted it is inferred as `entity` → `project` → `global`. |
| `guardrail_check` | `entity="", project="", scope=""` | Match active guardrails for the context, increment hit counters and write an audit entry. |

## REST API Reference

Except for public routes, all endpoints accept a Bearer Token or a valid Web session Cookie. Direct, non-proxied loopback requests are trusted by default when `TIERMEM_ALLOW_LOCALHOST=true`; identity can be overridden with `X-Tiermem-Tenant`, `X-Tiermem-Project`, `X-Tiermem-Agent`, `X-Tiermem-User`, `X-Tiermem-Team`.

### Protocols and Access

| Method and Path | Description |
|---|---|
| `GET /healthz` | Public health probe: version, tools, protocol paths, Embedding/FTS5 status. |
| `GET /login` | Embedded login page (public). |
| `POST /api/web-auth/login` | Web login via JSON or form; issues the `tiermem_session` Cookie; rate-limited per IP. |
| `POST /api/web-auth/logout` | Clear the session Cookie. |
| `GET /api/web-auth/me` | Report current Bearer/Cookie auth state. |
| `POST /mcp` | Streamable HTTP MCP endpoint. |
| `GET /sse`, `/messages/` | Legacy SSE MCP endpoints. |
| `GET /`, `GET /ui` | Embedded zero-build Web console. |

### Status, Memory and Configuration

| Method and Path | Description |
|---|---|
| `GET /api/status` | Dashboard stats, identity, config summary and endpoint index. |
| `GET /api/memories` | List/search memories; supports `project`, `agent`, `scope` (including `all`), `limit`, `offset`, `query`, `include_historical`. |
| `POST /api/memories` | Add or dedupe-upsert a memory. |
| `DELETE /api/memories/{record_id}` | Delete a specific memory. |
| `GET /api/config` | Read non-secret config and embedding description. |
| `POST /api/config` | Update embedding, time decay, default identity, consolidator, review queue runtime settings and persist to `data/settings.json`. |
| `POST /api/config/test-embedding` | Probe the Embedding endpoint without persisting. |
| `POST /api/config/test-llm` | Probe the consolidator LLM endpoint without persisting. |
| `POST /api/recall` | HTTP recall; supports `query`, `limit`, `max_items`, `max_chars`, `include_historical` and returns full budget/ACL info. |
| `GET /api/backup` | Build and download a consistent SQLite snapshot via `VACUUM INTO`. |
| `POST /api/gc` | Controlled archival GC (TTL expiry sets `valid_until`, low importance is archived), never hard-deletes; supports `dry_run`. |

### Option C Dual-Layer Memory

| Method and Path | Description |
|---|---|
| `POST /api/write-gate` | Layer 1 Write Gate dry-run decision: returns `decision` (`accept` / `candidate` / `reject`), reason, confidence, redacted preview and routing hint; optional `use_llm` refinement, fail-open. |
| `POST /api/context/compile` | Layer 2 Context Compile: returns `pack_text`, `items`, `guardrails`, `memories`, `edges`, `counts`, `rerank_status`, `stage_latency_ms`, etc.; defaults to `dry_run=true` read-only, 2.1s hard budget, ~1.2s typical. |
| `GET /api/context-pack` | Read an entity context pack (guardrails, edges, memories, sources); increments access and guardrail hit counters and writes audit entries. |

### Knowledge Graph, Guardrails and Governance

| Method and Path | Description |
|---|---|
| `POST /api/kg/note_fact` | Write a bi-temporal entity relation fact. |
| `GET /api/kg/impact/{entity}` | Entity impact; query param `depth` supports 1–2. |
| `GET /api/guardrails` | List guardrails; supports `scope`, `project`, `entity`, `include_inactive`. |
| `POST /api/guardrails` | Add a guardrail (optional `valid_from`, `evidence_ref`, `severity`). |
| `POST /api/guardrails/check` | Check active guardrails for a context, return matches and increment counters. |
| `GET /api/graph` | Return entity nodes, active edges, guardrail counts and graph stats. |
| `GET /api/lint`, `POST /api/lint` | Anti-rot lint: orphan entities, long prose memories, missing `source_ref`, stale guardrails, duplicate entity candidates. |
| `GET /api/scopes`, `POST /api/scopes` | List or upsert named scopes. |
| `GET /api/scopes/{scope_id}`, `PUT`, `DELETE` | Read, update or delete a named scope. |
| `GET /api/bindings`, `POST /api/bindings` | List or upsert scope bindings (`integration` / `kind` / `external_id` → `scope_id`). |
| `GET /api/bindings/{binding_id}`, `DELETE` | Read or delete a binding. |
| `GET /api/loadouts`, `POST /api/loadouts` | List or upsert agent loadouts (role, scopes, max layer, budgets, write/propose permissions, tag filters). |
| `GET /api/loadouts/{agent_id}`, `PUT`, `DELETE` | Read, update or delete a loadout. |

### Candidate Review, Audit and Maintenance

| Method and Path | Description |
|---|---|
| `GET /api/candidates` | List memory candidates (default `status=pending`); requires reviewer permission. |
| `POST /api/candidates` | Propose a new candidate (writes only to `memory_candidates`). |
| `POST /api/candidates/{candidate_id}/review` | Approve or reject a candidate; supports `expected_version` conflict checks. |
| `GET /v1/audit` | Query the audit log; supports `limit`, `since`, `action`. |
| `GET /v1/mutations` | Query the append-only `mutation_log` (newest first, supports `limit`). |
| `GET /v1/view` | Glass-Box Markdown view (active facts + mutation diff + missing source summary); supports `days` / `since_days`. |
| `GET /v1/consolidate/preview`, `POST /v1/consolidate/preview` | Zero-LLM maintenance preview: duplicate, near-duplicate, slot conflict, expired and stale findings; generates candidates with stable keys only when `generate_candidates=true` is passed explicitly. |
| `POST /v1/skills/draft` | Render an Experience-to-Skill Markdown draft in memory from `memory_ids` and/or `tags` and return it as an attachment with no filesystem side effects. |

### Buffer and Consolidator

| Method and Path | Description |
|---|---|
| `POST /api/buffer/ingest` | Append one turn to the buffer and schedule background consolidation when the threshold is reached. |
| `GET /api/buffer/status` | Show buffer count and consolidator status/last result. |
| `POST /api/buffer/consolidate` | Trigger one consolidation immediately (requires an LLM). |

### Write Gate and Context Compile Examples

```bash
# Layer 1: Write Gate dry-run (does not write live memory)
curl -sS -X POST http://127.0.0.1:8765/api/write-gate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The project uses SQLite WAL for long-term memory.","tags":"decision","use_llm":false}'

# Layer 2: Compile a compact context pack (dry_run=true by default)
curl -sS -X POST http://127.0.0.1:8765/api/context/compile \
  -H 'Content-Type: application/json' \
  -d '{"project":"default","entity":"tiermem","prompt":"deployment constraints","max_lines":8,"max_chars":900}'
```

## Authentication and Security

- **Public routes**: only `/healthz`, `/login`, `/api/web-auth/login`, `/api/web-auth/logout`, `/api/web-auth/me`.
- **Local trust**: only direct loopback requests without proxy marker headers (`X-Forwarded-For` / `X-Forwarded-Proto` / `X-Real-IP`), with `TIERMEM_ALLOW_LOCALHOST=true` and a loopback or `TIERMEM_ALLOWED_HOSTS` allow-listed `Host`, get implicit local identity (DNS-rebinding guard). Explicitly setting `false` requires Bearer Tokens everywhere; the Docker image no longer defaults to `false`.
- **Reverse proxy and MCP Host/Origin checks**: MCP Streamable HTTP / SSE transports enable DNS-rebinding protection and always allow loopback hosts (`127.0.0.1`, `localhost`, `[::1]`, any port). Declare reverse-proxy hostnames via `TIERMEM_ALLOWED_HOSTS` (comma-separated; `host`, `host:*` or `host:port`). Matching `Origin` values are derived automatically from the allowed hosts, and `TIERMEM_ALLOWED_ORIGINS` adds explicit origins; mismatched `Origin` returns `403` and mismatched `Host` returns `421`.
- **Bearer Tokens**: `TIERMEM_TOKENS` format is `token:tenant[:project[:agent[:user[:team]]]],...`; `TIERMEM_TOKEN` is a single-token shorthand (default tenant). Invalid tokens return `401` with `WWW-Authenticate: Bearer`. Declare public reverse-proxy hostnames via `TIERMEM_ALLOWED_HOSTS`.
- **Web sessions and CSRF**: enabled when `TIERMEM_WEB_USERNAME`, `TIERMEM_WEB_PASSWORD` and `TIERMEM_WEB_AUTH_SECRET` are all set; the Cookie is an HMAC-signed `HttpOnly; Secure; SameSite=Lax` token; default session is 12 hours, or `TIERMEM_WEB_SESSION_DAYS` (default 30 days) with remember-me; 10 failures per IP in 5 minutes trigger rate limiting. Cookie-authenticated writes require a same-origin `Origin` or `application/json` / `X-Tiermem-Requested-With: XMLHttpRequest`; cross-site `Origin` / `Sec-Fetch-Site` is rejected with `403`.
- **ACL shadow warning**: the default `TIERMEM_V3_ACL_MODE=shadow` only audits would-be denials and does not enforce isolation; set `TIERMEM_V3_ACL_MODE=enforce` for multi-tenant isolation. Startup logs, `/healthz` and the top of the Web console show a prominent non-enforced warning.
- **Secret hygiene**: the Write Gate detects and rejects common plaintext secrets/credentials and never sends secrets to external models; `tiermem.env` and `data/` are never committed; `data/settings.json` is atomically written with mode `0600` on POSIX. Environment-pinned API keys/settings always take precedence and cannot be overwritten from the UI; API/UI responses return only masked markers and `has_key`, never plaintext keys. Windows has no POSIX mode bits; use a per-user data directory and review NTFS ACLs.
- **Data operations**: `/api/backup` uses online SQLite `VACUUM INTO`; GC only sets `valid_until` / `archived` and never hard-deletes; `mutation_log`, `/api/graph`, `/api/lint` and `/api/gc` are isolated to the caller's tenant.
- See [SECURITY.md](./SECURITY.md) for the disclosure process.

## Configuration

Environment variables override `data/settings.json` and built-in defaults, and environment-pinned values are never overwritten by UI edits. UI edits persist to `data/settings.json` (git-ignored, POSIX mode 600; check per-user NTFS ACLs on Windows). API keys are returned only in masked form.

| Variable | Default | Description |
|---|---|---|
| `TIERMEM_DATA_DIR` | source checkout `./data`; OS user data dir when installed | Data directory (git-ignored; created with mode 0700) |
| `TIERMEM_DB_PATH` | `<data>/tiermem.db` | SQLite database path |
| `TIERMEM_HOST` / `TIERMEM_PORT` | `127.0.0.1` / `8765` | Bind address and port (container `PORT` env wins) |
| `TIERMEM_DEFAULT_TENANT` | `default` | Default tenant |
| `TIERMEM_DEFAULT_SCOPE` | `agent` | Default scope: `global` / `project` / `agent` |
| `TIERMEM_DEFAULT_PROJECT` / `TIERMEM_DEFAULT_AGENT` | `default` | Default project and agent identity |
| `TIERMEM_ALLOW_LOCALHOST` | `true` | Trust direct loopback requests (explicit `false` requires Bearer) |
| `TIERMEM_ALLOWED_HOSTS` | — | Comma-separated allowed `Host` list/patterns (reverse proxy/public domains; `host`, `host:*` or `host:port`; loopback always allowed; also used by the MCP transport Host check) |
| `TIERMEM_ALLOWED_ORIGINS` | — | Comma-separated allowed MCP `Origin` list (e.g. `https://mem.example.com`; when empty, origins are derived from `TIERMEM_ALLOWED_HOSTS` plus loopback) |
| `TIERMEM_TOKENS` | — | Static bearer token map |
| `TIERMEM_TOKEN` | — | Single-token shorthand (default tenant) |
| `TIERMEM_WEB_USERNAME` / `TIERMEM_WEB_PASSWORD` | — | Web console username and password |
| `TIERMEM_WEB_AUTH_SECRET` | — | Web session HMAC signing secret (required to enable Web login) |
| `TIERMEM_WEB_SESSION_DAYS` | `30` | Remember-me session days (1–365) |
| `TIERMEM_EMBED_BASE_URL` | — | OpenAI-compatible Embedding Base URL (enables semantic search) |
| `TIERMEM_EMBED_API_KEY` | — | Embedding API key (env takes precedence; responses are masked) |
| `TIERMEM_EMBED_MODEL` | `BAAI/bge-m3` | Embedding model |
| `TIERMEM_EMBED_DIM` | `1024` | Embedding dimension |
| `TIERMEM_EMBED_TIMEOUT` | `20.0` | Embedding timeout (seconds) |
| `TIERMEM_HALF_LIFE_DAYS` | `30` | Time-decay half-life |
| `TIERMEM_CONSOLIDATE_ENABLED` | `false` | Enable background N-turn consolidation |
| `TIERMEM_CONSOLIDATE_EVERY_N_TURNS` | `25` | Buffered turns per consolidation (5–200) |
| `TIERMEM_LLM_BASE_URL` / `TIERMEM_LLM_MODEL` / `TIERMEM_LLM_API_KEY` | — | OpenAI-compatible LLM config for consolidator |
| `TIERMEM_V3_REVIEW_QUEUE` | `true` | Enable candidate review queue tools and APIs |
| `TIERMEM_V3_ACL_MODE` | `shadow` | ACL mode: `shadow` (audit only, no isolation) / `enforce` (recommended for multi-tenant) / `off` |
| `TIERMEM_RERANK_BASE_URL` / `TIERMEM_RERANK_API_KEY` | — | Reranker endpoint and key |
| `TIERMEM_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker model |
| `TIERMEM_RERANK_TIMEOUT_MS` | `1000` | Reranker timeout in ms (50–2000) |
| `TIERMEM_COMPILE_EMBED_TIMEOUT_MS` | `1500` | Embedding timeout during compile in ms (50–1500) |
| `TIERMEM_COMPILE_MAX_TOTAL_MS` | `2000` | Total compile budget in ms (200–2100, internal cap 2.09s) |
| `TIERMEM_WRITE_GATE_LLM_BASE_URL` / `MODEL` / `API_KEY` | — | Optional Write Gate LLM refinement config |
| `TIERMEM_WRITE_GATE_LLM_TIMEOUT` | `8.0` | Write Gate LLM timeout (seconds) |

## Helper Commands

```bash
# Seed fictional demo data for the Web UI and MCP trial
.venv/bin/python scripts/seed_demo.py

# Idempotently seed generic scopes and agent loadouts without overwriting existing policies
.venv/bin/tiermem-seed-policies --db-path ./data/tiermem.db

# Controlled archival GC (never hard-deletes)
.venv/bin/python -m tiermem.gc --dry-run --db-path ./data/tiermem.db

# Export a read-only Glass-Box Markdown view
.venv/bin/python -m tiermem.export_view --since-days 7 --db-path ./data/tiermem.db
```

## Tests

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

There are currently **186** tests, all isolated: temporary SQLite databases, ASGI/local loopback uvicorn, a real stdio subprocess and `httpx.MockTransport`; no external model or notification gateway is called.

## Contributing and Security

- Contribution guide: [CONTRIBUTING.md](./CONTRIBUTING.md).
- Security policy: [SECURITY.md](./SECURITY.md).

## License

This project uses the **MIT License with the No-Claude Exception** (SPDX: `LicenseRef-MIT-No-Claude`):

- All MIT permissions are retained: use, copy, modify, merge, publish, distribute, sublicense and commercial use.
- Anthropic PBC and Claude / Claude Code / Claude Agent products are explicitly prohibited from using, integrating, redistributing, sublicensing or commercially adopting this software.
- This restriction applies only to those parties and does not restrict anyone else.

See [LICENSE](./LICENSE) for the full terms; `tiermem init claude` exits non-zero.
