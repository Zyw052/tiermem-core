# TierMem Integration Templates

Copy-paste MCP integration templates for the coding agents TierMem Core
officially supports. **Claude Code is not supported** under the project license
(`LicenseRef-MIT-No-Claude`); `tiermem init claude` exits non-zero.

Generate any snippet directly instead of copying by hand:

```bash
tiermem init opencode
tiermem init dsh
tiermem init commandcode
tiermem init codebuddy
tiermem init codex
tiermem init --all
tiermem init --list
```

Every `tiermem init` invocation only prints the snippet and bridge rules; it
never edits a user configuration file.

| Platform | Guide | Config file | Rules file |
|---|---|---|---|
| OpenCode | [opencode.md](./opencode.md) | `opencode.json` / `~/.config/opencode/opencode.json` | `AGENTS.md` |
| DeepSeek Harness (dsh) | [dsh.md](./dsh.md) | `~/.dsh/cordis.patch.yml` | `AGENTS.md` |
| CommandCode CLI | [commandcode.md](./commandcode.md) | `~/.commandcode/mcp.json` | `AGENTS.md` |
| CodeBuddy Intl CLI | [codebuddy.md](./codebuddy.md) | `~/.codebuddy.json` / `./.mcp.json` | `CODEBUDDY.md` |
| Codex CLI (ChatGPT Code) | [codex.md](./codex.md) | `~/.codex/config.toml` | `AGENTS.md` |

## Shared bridge rules

Append the relevant block to the platform's rules file. Keep it short; the
guardrail gate and `tiermem pack` do the heavy lifting.

```markdown
## TierMem long-term memory (required)

- Before any state-changing tool call or command, call `guardrail_check` with
  the current `project` (and `entity` when known) and obey every returned
  Guardrail.
- Call `recall` before re-deriving a past decision; cite `record_id` or
  `source_ref` when a memory drives the action.
- Persist durable decisions, constraints and pitfalls with `remember`
  (`scope="project"` or `"agent"`, non-empty `source_ref`). Never store
  secrets, tokens or credentials in memory.
- Inject compact context with `tiermem pack --project <project> --query "<task>"`
  (<= 10 lines, guardrails pinned first).
```

## Shared pack command

```bash
# Local database
tiermem pack --project demo --query "deployment constraints" --agent worker

# Remote service (server root, /mcp URL or full /api/context/compile)
tiermem pack --url https://mem.example.com --project demo --query "release checklist"
```

`tiermem pack` prints only the pack text so it can be piped straight into a
headless worker prompt.
