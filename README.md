# tiermem-core

Single-file SQLite long-term memory for AI agents, exposed over MCP with an
embedded zero-build Web UI. No AstrBot plugin, no Docker/Postgres/Redis/Milvus,
no external vector database, no numpy, no Node build step.

- **One database file**: `data/tiermem.db` (SQLite WAL)
- **Search**: FTS5 + BM25 lexical ranking, optional time-decay and lightweight
  1-hop knowledge graph; optional OpenAI-compatible embeddings (e.g. ModelScope
  `BAAI/bge-m3`) stored as float32 BLOBs and reranked with pure-Python cosine
- **Scopes**: `global` (whole tenant) · `project` (same project) · `agent`
  (same project + agent). Wider scopes stay visible to narrower callers.
- **One process**: FastMCP + Starlette + uvicorn, typically < 100 MB RSS

## Run

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/tiermem-mcp --host 127.0.0.1 --port 8765
# or: .venv/bin/uvicorn tiermem.server:app --host 0.0.0.0 --port 8765
```

Open <http://127.0.0.1:8765/> for the dashboard.

## Endpoints

| Path | Purpose |
|---|---|
| `/mcp` | Streamable HTTP MCP (Antigravity, OpenCode, AstrBot, Claude, …) |
| `/sse` + `/messages/` | legacy SSE fallback (Muse / Qoder) |
| `/healthz` | public health probe |
| `/` · `/ui` | embedded Memory & Settings UI |
| `/api/status` | dashboard stats + config summary |
| `/api/memories` | `GET` list/search · `POST` add · `DELETE /api/memories/{id}` |
| `/api/config` | `GET` settings · `POST` update embedding/decay/defaults |
| `/api/backup` | one-click SQLite snapshot download (`VACUUM INTO`) |

## MCP tools

`remember` · `recall` · `forget` · `profile` · `list`

```json
{
  "mcpServers": {
    "tiermem": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer ${TIERMEM_TOKEN}" }
    }
  }
}
```

## Auth

- **Localhost** is trusted by default (no token); tenant/project/agent can be
  overridden with `X-Tiermem-Tenant`, `X-Tiermem-Project`, `X-Tiermem-Agent`.
- **Remote** requests require `Authorization: Bearer <token>` matching
  `TIERMEM_TOKENS` (`token:tenant[:project[:agent[:user]]],...`).
- Set `TIERMEM_ALLOW_LOCALHOST=false` to require bearer tokens everywhere.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `TIERMEM_DATA_DIR` | `./data` | data directory (git-ignored) |
| `TIERMEM_DB_PATH` | `<data>/tiermem.db` | SQLite file |
| `TIERMEM_HOST` / `TIERMEM_PORT` | `127.0.0.1` / `8765` | bind address |
| `TIERMEM_DEFAULT_TENANT` | `default` | tenant for localhost |
| `TIERMEM_DEFAULT_PROJECT` / `TIERMEM_DEFAULT_AGENT` | `default` | identity defaults |
| `TIERMEM_TOKENS` | — | static bearer token map |
| `TIERMEM_EMBED_BASE_URL` | — | OpenAI-compatible base URL |
| `TIERMEM_EMBED_API_KEY` | — | embedding key (env only, never committed) |
| `TIERMEM_EMBED_MODEL` | `BAAI/bge-m3` | embedding model |
| `TIERMEM_HALF_LIFE_DAYS` | `30` | time-decay half-life |

UI edits persist to the git-ignored `data/settings.json`. Secrets live only in
the environment or that local file; nothing sensitive is committed.

## Test

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
```

## License

MIT
