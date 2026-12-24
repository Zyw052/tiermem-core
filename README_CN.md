[简体中文](./README_CN.md) | [English](./README.en.md) | [默认入口](./README.md)

# TierMem Core

[![CI](https://github.com/Zyw052/tiermem-core/actions/workflows/ci.yml/badge.svg)](https://github.com/Zyw052/tiermem-core/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-186%20passed-brightgreen.svg)](#测试)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20No--Claude-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-http%20%2B%20stdio-6f42c1.svg)](#mcp-工具)

> 面向 AI Agent 的独立、跨 Agent 共享长期记忆中枢：单个 SQLite 文件即可提供混合检索、知识图谱、Option C 双层记忆、MCP、REST API 与内置零构建 Web UI。采用 **MIT + No-Claude Exception**（`LicenseRef-MIT-No-Claude`），明确禁止 Anthropic / Claude Code 集成复用。

<sub>注：与学术论文 TierMem（FreedomIntelligence）无关，本项目是可独立部署的工程实现，面向多 Agent 共享记忆。</sub>

```bash
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --transport stdio
```

TierMem Core 是一个可独立部署的开源长期记忆服务。它不依赖外部向量数据库、PostgreSQL、Redis、Milvus、numpy 或前端构建链，默认以单个 Python 进程运行，让多个 Agent 通过 MCP 或 HTTP 共享同一份长期记忆。**零付费 API Key**：默认启用 SQLite + FTS5（中文按字切分）+ 知识图谱 + 护栏；Embedding、Reranker、LLM 全部可选，不可用时自动 fail-open 到确定性路径。

## 界面预览

![TierMem Web 控制台总览](./docs/assets/web-console-overview.png)

| 记忆列表 | 护栏与上下文检查 |
| --- | --- |
| ![TierMem 记忆列表视图](./docs/assets/web-console-memories.png) | ![TierMem 护栏视图](./docs/assets/web-console-guardrails.png) |

<sub>截图来自 `scripts/seed_demo.py` 灌入纯虚构数据的本地演示实例，不含任何真实凭据或隐私数据。</sub>

## 核心亮点

- **跨 Agent 共享记忆**：`global` / `project` / `agent` 三级作用域；更宽作用域对更窄调用方可见，支持多客户端（MCP stdio、Streamable HTTP、SSE 与 REST）共享同一记忆库。
- **单文件 SQLite**：默认 `data/tiermem.db`，WAL 模式；FTS5/BM25 词法检索，中文按字切分；无需外部向量库。
- **可选语义检索**：兼容 OpenAI 接口的 Embedding（默认模型 `BAAI/bge-m3`，float32 BLOB 存储，纯 Python 余弦计算）与可选 Reranker（默认 `BAAI/bge-reranker-v2-m3`）。
- **知识图谱**：双时态有向事实（`kg_entities` + `kg_edges`，`valid_from` / `valid_until`），实体影响分析，1-hop 图谱加权召回。
- **护栏优先**：`global` / `project` / `entity` 作用域护栏，编译上下文时始终置顶且不截断；未绑定项目的调用也会召回全局与提示实体记忆并保留相关护栏。
- **Option C 双层记忆**：
  - **Layer 1 写入门控**（`POST /api/write-gate`，或 `remember` / `ingest_turn` 的 `gate=true`）：确定性规则优先，可选 LLM 精修；输出 `accept` / `candidate` / `reject`，密钥与凭据永不下发外部模型。
  - **Layer 2 上下文编译**（`POST /api/context/compile`）：Guardrails 置顶 → BM25 + Vector + KG → 确定性排序与 MMR → 可选 Reranker（硬超时 + 熔断），典型约 1.2s、硬预算 2.1s，失败自动 fail-open。
- **可信治理（玻璃箱）**：`revision`、`evidence_refs`、`memory_evidence`、候选审核队列、`audit_log`、`mutation_log`、双时态软替换，写入、变更与候选审核全程可查（玻璃箱可审计），以及 `shadow` / `enforce` / `off` ACL 模式与 Agent Loadout。
- **工程友好**：MCP stdio / Streamable HTTP / SSE、Docker（支持平台 `PORT`）、CNB 云原生开发一键试用、可选 N 轮对话 LLM 归纳器、零 LLM 维护预览与 Skill 草稿、`VACUUM INTO` 在线备份、受控归档 GC（永不硬删除）、中文内置 Web 控制台。
- **可验证**：186 项自动化测试，全部隔离运行（临时 SQLite、ASGI/本地 uvicorn、HTTP MockTransport，无外部网关或模型回调）；`tiermem init` / `tiermem pack` 均有 CLI 端到端测试。
- **多平台官方兼容（不含 Claude Code）**：OpenCode、DeepSeek Harness (dsh)、CommandCode CLI、CodeBuddy Intl CLI、Codex CLI 与通用 headless 编排器，一条 `tiermem init <platform>` 生成可用 MCP 配置与最小 bridge 规则。

## 架构总览

```mermaid
flowchart TB
  subgraph Agents["编码 Agent（不含 Claude Code）"]
    OC["OpenCode"]
    DSH["DeepSeek Harness (dsh)"]
    CMD["CommandCode CLI"]
    CB["CodeBuddy Intl CLI"]
    CX["Codex CLI"]
    HL["Headless 编排器"]
  end
  Agents -->|"MCP stdio / Streamable HTTP / REST"| AUTH["协议与鉴权<br/>tenant · project · agent"]
  AUTH --> GATE{"行动前 guardrail_check"}
  GATE -->|"命中护栏"| STOP["阻断 / 升级"]
  GATE -->|"通过"| ACT["执行动作 / 写入"]
  ACT --> DB[("Single-Writer<br/>SQLite WAL")]
  DB --> RET["混合检索<br/>FTS5/BM25 + 可选向量<br/>时间衰减 + 1-hop KG"]
  RET --> COMP["compiler.py<br/>MEMORY PACK 编译 ≤10 行"]
  DB --> READERS["All-Reader workers<br/>最小作用域规则/坑位"]
  DB --> MASTER["Master agent<br/>global + project 上下文"]
  READERS --> COMP
  MASTER --> COMP
  COMP --> PACK["MEMORY PACK<br/>护栏 → 记忆 → 关系边"]
  PACK --> Agents
```

### 四层设计

1. **混合检索层**：SQLite FTS5/BM25（中文按字切分）+ 可选向量 + 时间衰减 + 1-hop 知识图谱，单文件、零外部依赖；Embedding / Reranker 不可用时自动 fail-open。
2. **MEMORY PACK 编译层**：`compiler.py` 把检索结果压成 **≤10 行**的紧凑上下文包；护栏（guardrails）始终置顶且不截断，其余记忆按确定性排序 + MMR 去重，2.1s 硬预算，超时自动降级。
3. **Single-Writer / All-Reader 隔离层**：SQLite WAL 单写者串行化写入，消除多 Agent 写冲突；读者（worker）只注入所属 `agent` / `project` 的最小作用域规则与坑位，主 Agent（master）才加载全局上下文，避免 worker 上下文膨胀。
4. **行动前护栏闸门**：任何有副作用的工具调用或命令前先执行 `guardrail_check`；`global` / `project` / `entity` 护栏命中即阻断或升级，命中计数与审计日志可追溯。

### 解决的四个核心痛点

| 痛点 | TierMem 解法 |
|---|---|
| 跨会话失忆 | 单一 SQLite 长期库 + `recall` / `remember`，换 CLI、换会话仍共享同一份记忆 |
| 每个 CLI 重复维护 AGENTS.md / rules | 规则只维护一份；`tiermem init <platform>` 生成各客户端 MCP 片段与最小 bridge 规则 |
| worker 上下文膨胀、重复踩坑 | `tiermem pack` 输出 ≤10 行 MEMORY PACK；worker 仅见 `agent` 作用域规则与坑位，全局上下文留给 master |
| 多 Agent 记忆写冲突 | Single-Writer（WAL 单写者）+ 去重 + 双时态软替换，历史不丢、并发不互相覆盖 |

### 多平台接入（明确不含 Claude Code）

TierMem 官方强兼容以下非 Claude 编码代理；`tiermem init` 只打印配置，不会改动你的用户配置文件：

| 平台 | 命令 | 配置文件 | 规则文件 |
|---|---|---|---|
| OpenCode | `tiermem init opencode` | `opencode.json` / `~/.config/opencode/opencode.json` | `AGENTS.md` |
| DeepSeek Harness (dsh) | `tiermem init dsh` | `~/.dsh/cordis.patch.yml` | `AGENTS.md` |
| CommandCode CLI | `tiermem init commandcode` | `~/.commandcode/mcp.json` | `AGENTS.md` |
| CodeBuddy Intl CLI | `tiermem init codebuddy` | `~/.codebuddy.json` / `./.mcp.json` | `CODEBUDDY.md` |
| Codex CLI (ChatGPT Code) | `tiermem init codex` | `~/.codex/config.toml` | `AGENTS.md` |

```bash
# 本地 stdio（默认）：生成 uvx 启动的 MCP 片段
tiermem init opencode
tiermem init dsh
tiermem init codex --transport http --url https://mem.example.com/mcp

# 一次输出全部平台 / 仅查看支持列表
tiermem init --all
tiermem init --list
```

复制粘贴模板见 [`docs/integrations/`](./docs/integrations/)（[索引](./docs/integrations/README.md)）。`tiermem init claude` / `claude-code` 会以非零退出码拒绝并提示 No-Claude License。

### 生成 ≤10 行 MEMORY PACK

```bash
# 本地数据库：输出纯 pack_text，可直接 pipe 给 headless worker 的 prompt
tiermem pack --project demo --query "部署约束" --agent worker \
  --max-items 12 --max-lines 10 --max-chars 1200

# 远程服务：--url 可传服务根、/mcp 或完整 /api/context/compile
tiermem pack --url https://mem.example.com --token "$TIERMEM_TOKEN" \
  --project demo --query "发布检查"
```

- stdout 只有 pack 文本（护栏置顶 → 记忆 → 关系边），不含日志；空结果则不输出。
- `--max-lines` 默认 10、`--max-chars` 默认 1200、`--max-items` 默认 12，预算由编译层强制执行。

## 30 秒快速开始

### 零付费 API Key、一行命令启动

默认配置只需要 SQLite + FTS5 + KG，**不需要任何付费 API Key、env 文件或外部数据库**：

```bash
# 立即从 GitHub 运行（uvx，无需 clone 或手动建虚拟环境）
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --host 127.0.0.1 --port 8765

# PyPI 发布后（当前待发布；发布后可使用以下命令）
# uvx --from tiermem-core tiermem-mcp --host 127.0.0.1 --port 8765
# uvx --from tiermem-core tiermem --host 127.0.0.1 --port 8765

# 本地 MCP stdio 模式（数据持久化在本机 SQLite；适合本地 MCP 客户端）
uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --transport stdio
```

打开 `http://127.0.0.1:8765/` 即可使用内置控制台；`GET /healthz` 为公开健康探针。

### 1. 环境变量模板（全部可选）

将下列内容保存为本机文件 `tiermem.env`（`chmod 600`，切勿提交到版本库；仓库 `.gitignore` 已忽略 `tiermem.env*`）。不创建该文件也可以直接启动，下述 Embedding / Reranker / LLM 均为可选增强。所有路径与域名均为通用占位符，请按实际环境替换。

```bash
# tiermem.env —— 仅本机保存，权限 600
TIERMEM_HOST=127.0.0.1
TIERMEM_PORT=8765
# 静态 Bearer Token 映射：token:tenant[:project[:agent[:user[:team]]]]，多个以逗号分隔
TIERMEM_TOKENS=change-me-to-a-long-random-token:default:default:default

# 可选：OpenAI 兼容 Embedding 端点（不配置时完全可用：SQLite + FTS5 + KG）
# TIERMEM_EMBED_BASE_URL=https://embed.example.com/v1
# TIERMEM_EMBED_MODEL=BAAI/bge-m3
# TIERMEM_EMBED_DIM=1024
# TIERMEM_EMBED_API_KEY=change-me

# 可选：Reranker 端点
# TIERMEM_RERANK_BASE_URL=https://rerank.example.com/v1
# TIERMEM_RERANK_MODEL=BAAI/bge-reranker-v2-m3
# TIERMEM_RERANK_TIMEOUT_MS=1000

# 可选：N 轮对话 LLM 归纳器
# TIERMEM_LLM_BASE_URL=https://llm.example.com/v1
# TIERMEM_LLM_MODEL=your-model
# TIERMEM_LLM_API_KEY=change-me
# TIERMEM_CONSOLIDATE_ENABLED=false
# TIERMEM_CONSOLIDATE_EVERY_N_TURNS=25

# 可选：内置 Web UI 登录会话
# TIERMEM_WEB_USERNAME=admin
# TIERMEM_WEB_PASSWORD=change-me
# TIERMEM_WEB_AUTH_SECRET=change-me-to-a-long-random-secret
```

数据目录默认在可写的源码检出（根目录含 `pyproject.toml` 与 `src/tiermem/__init__.py`）下使用 `./data/` 以保持兼容；通过 `pip`/wheel 安装到非源码环境时自动回退到系统标准用户数据目录（Linux: `$XDG_DATA_HOME/tiermem` 或 `~/.local/share/tiermem`；macOS: `~/Library/Application Support/tiermem`；Windows: `%LOCALAPPDATA%/tiermem`）并自动创建。数据库默认 `<data>/tiermem.db`，可通过 `TIERMEM_DATA_DIR` / `TIERMEM_DB_PATH` 覆盖。

### 2. 本地启动

```bash
git clone https://github.com/Zyw052/tiermem-core.git
cd tiermem-core
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"

# HTTP 模式同时提供 /mcp（Streamable HTTP）、/sse、REST API 与 Web UI
.venv/bin/tiermem-mcp --host 127.0.0.1 --port 8765
# 也可使用：.venv/bin/tiermem --host 127.0.0.1 --port 8765
# 也可使用：.venv/bin/uvicorn tiermem.server:app --host 0.0.0.0 --port 8765

# 本地 MCP stdio 模式（不会启动 HTTP 端口）
.venv/bin/tiermem-mcp --transport stdio
```

启用 HTTP 模式时打开 `http://127.0.0.1:8765/` 即可使用内置控制台；`GET /healthz` 为公开健康探针。`--transport stdio` 仅通过标准输入输出提供 MCP，查询和写入持久化到本地 SQLite。

### 3. 可选：CNB.cool 云原生开发一键试用

仓库根目录提供 `.cnb.yml`（`$: vscode:` 云原生工作区）与 `scripts/seed_demo.py`：CNB 工作区启动时会自动安装 TierMem、灌入纯虚构的通用开发者示例数据，并在后台启动 `http://127.0.0.1:8765/` 供网页控制台与 MCP 试用。也可在本地预览示例数据：

```bash
.venv/bin/python scripts/seed_demo.py
```

### 4. 可选：systemd 部署（通用示例）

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

公网访问建议放在 HTTPS 反向代理之后，例如对外暴露 `https://mem.example.com/mcp`，并始终要求 `Authorization: Bearer <token>`。

### 5. 可选：Docker 部署（通用示例）

```bash
# 推荐：使用 docker-compose.yml + .env.example（挂载 ./data:/data）
cp .env.example .env
docker compose up -d --build

# 或直接运行镜像
docker build -t tiermem-core .
docker run -d --name tiermem-core \
  -p 127.0.0.1:8765:8765 \
  -v tiermem-data:/data \
  -e TIERMEM_TOKENS=change-me-to-a-long-random-token:default:default:default \
  tiermem-core
curl -fsS http://127.0.0.1:8765/healthz
```

- 镜像内置 `TIERMEM_DATA_DIR=/data`、`TIERMEM_HOST=0.0.0.0`、`TIERMEM_PORT=8765`；平台注入的 `PORT` 或显式 `TIERMEM_PORT` 仍可覆盖为任意端口（兼容既有 8421 等部署）。
- 镜像不再硬编码 `TIERMEM_ALLOW_LOCALHOST=false` 造成首次启动锁死；若显式设置为 `false`，则严格拒绝本机匿名信任并要求 Bearer Token。
- 首次启动若未配置 `TIERMEM_TOKENS` 或完整 `TIERMEM_WEB_*`，启动日志会输出明确的安全配置指引，避免静默 `401`；请参考 `.env.example` 配置访问凭据。
- 单 worker 约束：SQLite 单连接与进程内锁/限流/熔断要求每个数据库仅运行 1 个 HTTP worker；`--workers > 1` 或 `WEB_CONCURRENCY > 1` 会在启动前以明确错误快速失败，请勿对同一数据库启动多个副本。
- 持久化数据请挂载 `/data`；Embedding / Reranker / LLM 为可选增强，不配置即可运行。

## 接入 MCP 客户端

### Streamable HTTP / SSE

最小 `mcp_config.json` 示例（远程部署请替换为你的 HTTPS 入口）：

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

- 本地直连可改为 `"url": "http://127.0.0.1:8765/mcp"`。
- 兼容旧式 SSE 的客户端可使用 `"type": "sse"` 与 `"/sse"` 端点。
- 公开路由仅 `/healthz`、`/login`、`/api/web-auth/*`；`/mcp`、`/sse`、`/messages/` 在远程或经代理访问时必须携带 Bearer Token。

### 本地 STDIO（含 ModelScope MCP 广场配置）

本地客户端可直接通过 stdio 启动 TierMem，SQLite 文件持久化在用户本机：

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

PyPI 发布后可将 `args` 改为 `["--from", "tiermem-core", "tiermem-mcp", "--transport", "stdio"]`（当前 PyPI 包待发布）。

**ModelScope 魔搭 MCP 广场注意事项**：

- 平台“快速创建”要求仓库根目录 `README.md` 中存在 STDIO 配置块；PyPI 发布后建议使用简短形式：`{"command":"uvx","args":["--from","tiermem-core","tiermem-mcp","--transport","stdio"]}`（JSON 内不要写注释）。
- 魔搭 Hosted 运行在阿里云函数计算（无状态 Serverless 实例），**本地 SQLite 文件不保证持久化**，冷启动或多实例可能丢库。TierMem 只建议选择「**仅本地可用**」的 STDIO 方式；如需远程托管，请把自托管的持久后端通过 StreamableHTTP 反向代理接入：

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

## 与同类方案对比

| 维度 | TierMem Core | Mem0 | Zep | Letta | 本地 Markdown |
|---|---|---|---|---|---|
| 运行形态 | 单进程 + 单文件 SQLite，内置 MCP/REST/Web UI | 记忆库或托管服务 | 独立记忆服务端 | 完整 Agent 运行时/服务端 | 本地文本文件 |
| 外部依赖 | 无（FTS5 内置于 SQLite；向量/LLM 可选） | 通常需向量库或托管模型 | 通常需服务端与持久化存储 | 通常需服务端与持久化存储 | 无 |
| 检索与治理 | BM25 + 可选向量 + KG + 护栏 + 候选审核 + 审计 | 以记忆抽取与检索为主 | 以时序对话记忆与图检索为主 | 以 Agent 状态与记忆为主 | 依赖人工或外部检索工具 |
| 数据位置 | 默认全本地单文件 | 取决于部署 | 取决于部署 | 取决于部署 | 本地 |
| 适用场景 | 多 Agent 共享长期记忆、可审计、轻部署 | 应用内嵌记忆 | 对话时序记忆 | 完整 Agent 平台 | 轻量笔记/提示词 |

> 上表为结构性对比（截至 2026-12），各项目能力与部署方式请以官方文档为准。

## 核心概念

- **作用域（Scope）**：`global`（整个租户）、`project`（同项目）、`agent`（同项目 + 同 Agent）。更宽作用域始终对更窄调用方可见。
- **双时态与原子槽位**：通过 `supersedes_id` 或 `entity` + `attr` + `val` 写入，旧活跃记录以 `valid_until` 软替换并完整保留历史；空 `source_ref` 会标记 `meta.orphan_source=true`。
- **溯源与审核**：记忆携带 `revision` 与 `evidence_refs`，证据写入 `memory_evidence`；`propose_memory` 只进入 `memory_candidates` 的 `pending` 状态，`review_candidate` 审批通过后才晋升为实时记忆。
- **审计与变更日志**：写路径追加 `audit_log`；双时态变更与 GC 动作追加 `mutation_log`。
- **ACL 与 Loadout**：`TIERMEM_V3_ACL_MODE=shadow|enforce|off`；`enforce` 模式在 FTS/LIKE 排序前施加 SQL 级 ACL 谓词，未知 Agent 失败关闭。`tiermem-seed-policies` 可补齐通用 `global` / `project` / `agent` 作用域及 `cto` / `assistant` / `worker` / `reader` 预设。
- **Fail-open**：Embedding、Reranker、写入门控 LLM、归纳器 LLM 任一不可用或超时，服务自动降级到确定性路径，不阻塞主流程。

## MCP 工具

服务当前注册 13 个 MCP 工具（`/mcp` Streamable HTTP、`/sse` 兼容端点以及 `--transport stdio` 均可用）：

| 工具 | 参数（含默认值） | 说明 |
|---|---|---|
| `remember` | `text, scope="", project="", agent="", user_id="", tags="", meta=None, related_to="", dedupe_key="", dedupe=True, importance=None, ttl_days=None, supersedes_id=None, entity="", attr="", val="", source_ref="", evidence_refs=None, gate=False` | 写入或 upsert 一条长期记忆；同作用域按 `dedupe_key`、内容哈希、近似内容去重；`gate=true` 时先经过 Layer 1 写入门控。 |
| `recall` | `query, scope="", project="", agent="", limit=6, user_id="", include_historical=False` | FTS5/BM25 + 时间衰减 + 可选向量与 1-hop KG 检索；返回 `score_breakdown`、`filtered_out`、`budget`、`acl`。 |
| `forget` | `record_id="", scope="", project="", agent="", confirm=False` | 删除单条记录，或按范围批量擦除（未指定范围时需 `confirm=true`）。 |
| `profile` | `project="", agent=""` | 返回身份、记忆统计、检索模式、Embedding 描述与作用域列表。 |
| `list` | `scope="", project="", agent="", limit=20, offset=0, query="", since=0.0, include_historical=False` | 按时间倒序列出调用方可见记忆。 |
| `ingest_turn` | `text, role="user", scope="", project="", agent="", user_id="", meta=None, gate=False` | 缓冲一轮对话；达到 `TIERMEM_CONSOLIDATE_EVERY_N_TURNS` 且启用归纳器时后台归纳。 |
| `propose_memory` | `text, scope="", project="", agent="", user_id="", tags="", meta=None, dedupe_key="", evidence_refs=None, reason=""` | 仅写入 `memory_candidates`（`pending`），绝不修改实时记忆。受 `TIERMEM_V3_REVIEW_QUEUE`（默认开启）控制。 |
| `list_candidates` | `status="pending", scope="", project="", agent="", limit=20, offset=0` | 按状态与作用域列出候选。 |
| `review_candidate` | `candidate_id, decision, reason="", expected_version=None, reviewer=""` | `approve` / `reject` 候选；支持乐观锁 `expected_version`；通过时写入实时记忆、证据行与审计日志。 |
| `note_fact` | `src, relation, dst, fact, source_ref="", confidence=0.8, src_kind="unknown", dst_kind="unknown"` | 记录双时态有向事实三元组；同一活跃三元组自动以 `valid_until` 软替换。 |
| `kg_impact` | `entity, depth=1` | 返回实体的 1–2 跳影响子图、入/出边计数与来源引用。 |
| `add_guardrail` | `rule, scope="", entity="", severity="hard", evidence_ref="", project=""` | 新增护栏；未指定 `scope` 时按 `entity` → `project` → `global` 自动推断。 |
| `guardrail_check` | `entity="", project="", scope=""` | 按上下文匹配活跃护栏，并递增命中计数、写入审计日志。 |

## REST API 参考

除公开路由外，以下接口接受 Bearer Token 或有效 Web 会话 Cookie；直连且未经过代理的本机回环请求在 `TIERMEM_ALLOW_LOCALHOST=true` 时默认信任，可通过 `X-Tiermem-Tenant`、`X-Tiermem-Project`、`X-Tiermem-Agent`、`X-Tiermem-User`、`X-Tiermem-Team` 覆盖身份。

### 协议与准入

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 公开健康探针：版本、工具列表、协议路径、Embedding/FTS5 状态。 |
| `GET /login` | 内置登录页（公开）。 |
| `POST /api/web-auth/login` | Web 登录，支持 JSON 或表单；签发 `tiermem_session` Cookie；按 IP 限制失败次数。 |
| `POST /api/web-auth/logout` | 清除会话 Cookie。 |
| `GET /api/web-auth/me` | 查询当前 Bearer/Cookie 认证状态。 |
| `POST /mcp` | Streamable HTTP MCP 端点。 |
| `GET /sse`、`/messages/` | 兼容旧式 SSE 的 MCP 端点。 |
| `GET /`、`GET /ui` | 内置零构建 Web 控制台。 |

### 状态、记忆与配置

| 方法与路径 | 说明 |
|---|---|
| `GET /api/status` | 仪表盘统计、身份、配置摘要与端点索引。 |
| `GET /api/memories` | 列出/搜索记忆；支持 `project`、`agent`、`scope`（含 `all`）、`limit`、`offset`、`query`、`include_historical`。 |
| `POST /api/memories` | 新增或去重写入记忆。 |
| `DELETE /api/memories/{record_id}` | 删除指定记忆。 |
| `GET /api/config` | 读取非敏感配置与 Embedding 描述。 |
| `POST /api/config` | 更新 Embedding、时间衰减、默认身份、归纳器、审核队列等运行时设置并持久化到 `data/settings.json`。 |
| `POST /api/config/test-embedding` | 探测 Embedding 端点连通性（不持久化）。 |
| `POST /api/config/test-llm` | 探测归纳器 LLM 端点连通性（不持久化）。 |
| `POST /api/recall` | HTTP 检索；支持 `query`、`limit`、`max_items`、`max_chars`、`include_historical`，返回完整预算与 ACL 信息。 |
| `GET /api/backup` | 使用 `VACUUM INTO` 生成并下载 SQLite 一致性快照。 |
| `POST /api/gc` | 受控归档 GC（TTL 过期置 `valid_until`，低重要度归档），永不硬删除；支持 `dry_run`。 |

### Option C 双层记忆

| 方法与路径 | 说明 |
|---|---|
| `POST /api/write-gate` | Layer 1 写入门控干跑决策：返回 `decision`（`accept` / `candidate` / `reject`）、原因、置信度、脱敏预览与路由建议；可选 `use_llm` 精修，失败 fail-open。 |
| `POST /api/context/compile` | Layer 2 上下文编译：返回 `pack_text`、`items`、`guardrails`、`memories`、`edges`、`counts`、`rerank_status`、`stage_latency_ms` 等；默认 `dry_run=true` 只读，硬预算 2.1s，典型约 1.2s。 |
| `GET /api/context-pack` | 读取实体上下文包（含护栏、关系边、记忆与来源），会递增访问与护栏命中计数并写入审计日志。 |

### 知识图谱、护栏与治理

| 方法与路径 | 说明 |
|---|---|
| `POST /api/kg/note_fact` | 写入双时态实体关系事实。 |
| `GET /api/kg/impact/{entity}` | 实体影响范围；查询参数 `depth` 支持 1–2。 |
| `GET /api/guardrails` | 列出护栏；支持 `scope`、`project`、`entity`、`include_inactive`。 |
| `POST /api/guardrails` | 新增护栏（可指定 `valid_from`、`evidence_ref`、`severity`）。 |
| `POST /api/guardrails/check` | 按上下文检查活跃护栏，返回命中列表并递增计数。 |
| `GET /api/graph` | 返回实体节点、活跃关系边、护栏计数与图谱统计。 |
| `GET /api/lint`、`POST /api/lint` | 反腐烂巡检：孤立实体、长散文记忆、缺失 `source_ref`、陈旧护栏、重复实体候选。 |
| `GET /api/scopes`、`POST /api/scopes` | 列出或 upsert 命名作用域。 |
| `GET /api/scopes/{scope_id}`、`PUT`、`DELETE` | 读取、更新或删除命名作用域。 |
| `GET /api/bindings`、`POST /api/bindings` | 列出或 upsert 作用域绑定（`integration` / `kind` / `external_id` → `scope_id`）。 |
| `GET /api/bindings/{binding_id}`、`DELETE` | 读取或删除绑定。 |
| `GET /api/loadouts`、`POST /api/loadouts` | 列出或 upsert Agent Loadout（角色、作用域、层级、预算、写/提议权限、标签过滤）。 |
| `GET /api/loadouts/{agent_id}`、`PUT`、`DELETE` | 读取、更新或删除 Loadout。 |

### 候选审核、审计与维护

| 方法与路径 | 说明 |
|---|---|
| `GET /api/candidates` | 列出记忆候选（默认 `status=pending`）；需审核权限。 |
| `POST /api/candidates` | 提议新候选（只写 `memory_candidates`）。 |
| `POST /api/candidates/{candidate_id}/review` | 审批或拒绝候选；支持 `expected_version` 冲突检测。 |
| `GET /v1/audit` | 查询审计日志；支持 `limit`、`since`、`action`。 |
| `GET /v1/mutations` | 查询只追加的 `mutation_log`（倒序，支持 `limit`）。 |
| `GET /v1/view` | Glass-Box Markdown 视图（活跃事实 + 变更 Diff + 缺失来源统计）；支持 `days` / `since_days`。 |
| `GET /v1/consolidate/preview`、`POST /v1/consolidate/preview` | 零 LLM 维护预览：发现重复、近似重复、槽位冲突、过期与陈旧记录；仅显式传入 `generate_candidates=true` 时以稳定键生成候选。 |
| `POST /v1/skills/draft` | 按 `memory_ids` 和/或 `tags` 在内存中渲染 Experience-to-Skill Markdown 草稿并返回附件，无文件系统副作用。 |

### 缓冲与归纳器

| 方法与路径 | 说明 |
|---|---|
| `POST /api/buffer/ingest` | 写入一轮对话缓冲区，达到阈值时调度后台归纳。 |
| `GET /api/buffer/status` | 查看缓冲数量与归纳器状态/最近结果。 |
| `POST /api/buffer/consolidate` | 立即触发一次归纳（需配置 LLM）。 |

### 写入门控与上下文编译示例

```bash
# Layer 1：写入门控干跑（不写入实时记忆）
curl -sS -X POST http://127.0.0.1:8765/api/write-gate \
  -H 'Content-Type: application/json' \
  -d '{"text":"项目决定使用 SQLite WAL 作为长期记忆存储。","tags":"decision","use_llm":false}'

# Layer 2：编译紧凑上下文包（默认 dry_run=true）
curl -sS -X POST http://127.0.0.1:8765/api/context/compile \
  -H 'Content-Type: application/json' \
  -d '{"project":"default","entity":"tiermem","prompt":"部署约束","max_lines":8,"max_chars":900}'
```

## 认证与安全

- **公开路由**：仅 `/healthz`、`/login`、`/api/web-auth/login`、`/api/web-auth/logout`、`/api/web-auth/me`。
- **本机信任**：仅当请求来自直连回环地址、未携带代理标记头（`X-Forwarded-For` / `X-Forwarded-Proto` / `X-Real-IP`）、`TIERMEM_ALLOW_LOCALHOST=true` 且 `Host` 为回环或 `TIERMEM_ALLOWED_HOSTS` 白名单时，才以本机身份放行（防 DNS Rebinding）。显式设为 `false` 可强制所有请求携带 Bearer Token。Docker 镜像不再默认设置 `false`。
- **反向代理与 MCP Host/Origin 校验**：MCP Streamable HTTP / SSE 传输层启用 DNS Rebinding 防护，始终允许回环 Host（`127.0.0.1`、`localhost`、`[::1]`，含任意端口）。反向代理域名需通过 `TIERMEM_ALLOWED_HOSTS` 声明（逗号分隔，支持 `host`、`host:*`、`host:port`）；MCP 客户端的 `Origin` 头会自动按允许 Host 派生对应源，也可用 `TIERMEM_ALLOWED_ORIGINS` 显式追加，否则不匹配的 `Origin` 返回 `403`、不匹配的 `Host` 返回 `421`。
- **Bearer Token**：`TIERMEM_TOKENS` 格式为 `token:tenant[:project[:agent[:user[:team]]]],...`；`TIERMEM_TOKEN` 为单 Token 简写（默认租户）。无效 Token 返回 `401` 与 `WWW-Authenticate: Bearer`。远程公网部署请通过 `TIERMEM_ALLOWED_HOSTS` 声明允许的 `Host`。
- **Web 会话与 CSRF**：同时配置 `TIERMEM_WEB_USERNAME`、`TIERMEM_WEB_PASSWORD`、`TIERMEM_WEB_AUTH_SECRET` 后启用；Cookie 为 `HttpOnly; Secure; SameSite=Lax` 的 HMAC 签名令牌；默认会话 12 小时，勾选记住登录则使用 `TIERMEM_WEB_SESSION_DAYS`（默认 30 天）；同一 IP 5 分钟内失败 10 次触发限流。Web Cookie 写请求必须同源 `Origin`，或使用 `application/json` / `X-Tiermem-Requested-With: XMLHttpRequest`；跨站 `Origin` / `Sec-Fetch-Site` 将被 `403` 拒绝。
- **ACL shadow 警告**：默认 `TIERMEM_V3_ACL_MODE=shadow` 只记录“本应拒绝”的审计事件而不执行隔离；多租户隔离请设置 `TIERMEM_V3_ACL_MODE=enforce`。启动日志、`/healthz` 与 Web 控制台顶部会显示醒目的未强制执行提示。
- **密钥保护**：写入门控识别常见明文密钥/凭据并直接拒绝，且不会把密钥发送给外部模型；`tiermem.env` 与 `data/` 均不入库；`data/settings.json` 在 POSIX 下以 `0600` 原子写入。环境变量锁定的 API Key/运行项始终优先且不会被页面覆盖；API/UI 仅返回掩码与 `has_key`，不回显明文密钥。Windows 无 POSIX 权限位，请使用当前用户专用数据目录并检查 NTFS ACL。
- **数据操作**：`/api/backup` 使用 SQLite 在线 `VACUUM INTO`；GC 只做 `valid_until` / `archived` 软处理，永不硬删除；`mutation_log`、`/api/graph`、`/api/lint` 与 `/api/gc` 均按调用者租户隔离。
- 安全披露流程见 [SECURITY.md](./SECURITY.md)。

## 配置项

环境变量优先级高于 `data/settings.json` 与内置默认值，且被环境变量锁定的项不会被 UI 修改覆盖。UI 修改会持久化到 `data/settings.json`（git 忽略，POSIX 权限 600；Windows 请检查当前用户目录 NTFS ACL）。API Key 仅以掩码状态返回。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `TIERMEM_DATA_DIR` | 源码检出 `./data`；安装场景为用户数据目录 | 数据目录（git 忽略；自动创建 0700） |
| `TIERMEM_DB_PATH` | `<data>/tiermem.db` | SQLite 数据库路径 |
| `TIERMEM_HOST` / `TIERMEM_PORT` | `127.0.0.1` / `8765` | 监听地址与端口（容器内可由平台 `PORT` 覆盖） |
| `TIERMEM_DEFAULT_TENANT` | `default` | 默认租户 |
| `TIERMEM_DEFAULT_SCOPE` | `agent` | 默认作用域：`global` / `project` / `agent` |
| `TIERMEM_DEFAULT_PROJECT` / `TIERMEM_DEFAULT_AGENT` | `default` | 默认项目与 Agent 身份 |
| `TIERMEM_ALLOW_LOCALHOST` | `true` | 是否信任直连本机回环请求（显式 `false` 时严格要求 Bearer） |
| `TIERMEM_ALLOWED_HOSTS` | — | 逗号分隔的允许 `Host` 列表/模式（反向代理/公网域名，支持 `host`、`host:*`、`host:port`；回环默认允许，同时用于 MCP 传输层 Host 校验） |
| `TIERMEM_ALLOWED_ORIGINS` | — | 逗号分隔的 MCP 允许 `Origin` 列表（如 `https://mem.example.com`；为空时按 `TIERMEM_ALLOWED_HOSTS` 与回环自动派生） |
| `TIERMEM_TOKENS` | — | 静态 Bearer Token 映射 |
| `TIERMEM_TOKEN` | — | 单 Token 简写（默认租户） |
| `TIERMEM_WEB_USERNAME` / `TIERMEM_WEB_PASSWORD` | — | Web 控制台登录用户名与密码 |
| `TIERMEM_WEB_AUTH_SECRET` | — | Web 会话 HMAC 签名密钥（启用 Web 登录所必需） |
| `TIERMEM_WEB_SESSION_DAYS` | `30` | 记住登录的会话天数（1–365） |
| `TIERMEM_EMBED_BASE_URL` | — | OpenAI 兼容 Embedding Base URL（启用语义检索） |
| `TIERMEM_EMBED_API_KEY` | — | Embedding API Key（环境变量优先；响应仅掩码） |
| `TIERMEM_EMBED_MODEL` | `BAAI/bge-m3` | Embedding 模型 |
| `TIERMEM_EMBED_DIM` | `1024` | Embedding 维度 |
| `TIERMEM_EMBED_TIMEOUT` | `20.0` | Embedding 超时（秒） |
| `TIERMEM_HALF_LIFE_DAYS` | `30` | 时间衰减半衰期 |
| `TIERMEM_CONSOLIDATE_ENABLED` | `false` | 是否启用 N 轮对话后台归纳 |
| `TIERMEM_CONSOLIDATE_EVERY_N_TURNS` | `25` | 触发归纳的缓冲轮数（5–200） |
| `TIERMEM_LLM_BASE_URL` / `TIERMEM_LLM_MODEL` / `TIERMEM_LLM_API_KEY` | — | 归纳器兼容 OpenAI 的 LLM 配置 |
| `TIERMEM_V3_REVIEW_QUEUE` | `true` | 启用候选审核队列工具与接口 |
| `TIERMEM_V3_ACL_MODE` | `shadow` | ACL 模式：`shadow`（仅审计不隔离）/ `enforce`（多租户建议）/ `off` |
| `TIERMEM_RERANK_BASE_URL` / `TIERMEM_RERANK_API_KEY` | — | Reranker 端点与密钥 |
| `TIERMEM_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker 模型 |
| `TIERMEM_RERANK_TIMEOUT_MS` | `1000` | Reranker 超时毫秒（50–2000） |
| `TIERMEM_COMPILE_EMBED_TIMEOUT_MS` | `1500` | 上下文编译阶段 Embedding 超时毫秒（50–1500） |
| `TIERMEM_COMPILE_MAX_TOTAL_MS` | `2000` | 上下文编译总预算毫秒（200–2100，内部上限 2.09s） |
| `TIERMEM_WRITE_GATE_LLM_BASE_URL` / `MODEL` / `API_KEY` | — | 写入门控可选 LLM 精修配置 |
| `TIERMEM_WRITE_GATE_LLM_TIMEOUT` | `8.0` | 写入门控 LLM 超时（秒） |

## 辅助命令

```bash
# 灌入纯虚构演示数据（Web UI 与 MCP 试用）
.venv/bin/python scripts/seed_demo.py

# 幂等补齐通用作用域与 Agent Loadout，不覆盖已有策略
.venv/bin/tiermem-seed-policies --db-path ./data/tiermem.db

# 受控归档 GC（永不硬删除）
.venv/bin/python -m tiermem.gc --dry-run --db-path ./data/tiermem.db

# 导出只读 Glass-Box Markdown 视图
.venv/bin/python -m tiermem.export_view --since-days 7 --db-path ./data/tiermem.db
```

## 测试

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

当前共 **186** 项测试，全部隔离运行：使用临时 SQLite 数据库、ASGI/本地回环 uvicorn、真实 stdio 子进程与 `httpx.MockTransport`，不会访问外部模型或通知网关。

## 参与贡献与安全

- 贡献指南见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
- 安全策略见 [SECURITY.md](./SECURITY.md)。

## 许可证

本项目采用 **MIT + No-Claude Exception**（SPDX: `LicenseRef-MIT-No-Claude`）：

- 保留 MIT 的全部权限：使用、复制、修改、合并、发布、分发、再许可与商业使用；
- 明确禁止 Anthropic PBC 及 Claude / Claude Code / Claude Agent 等产品使用、集成、再分发、再许可或商业采用本项目；
- 该限制仅针对上述主体，不影响任何其他个人或组织。

完整条款见 [LICENSE](./LICENSE)；`tiermem init claude` 会以非零退出码拒绝。
