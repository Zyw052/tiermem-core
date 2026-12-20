# Codex CLI (ChatGPT Code)

Generate with `tiermem init codex` (add `--transport http --url <endpoint>` for
a remote server).

## Config

`~/.codex/config.toml` (or the directory named by `CODEX_HOME`).

Local stdio:

```toml
[mcp_servers.tiermem]
command = "uvx"
args = ["--from", "git+https://github.com/Zyw052/tiermem-core.git", "tiermem-mcp", "--transport", "stdio"]
env = { TIERMEM_DB_PATH = "/home/you/.tiermem/tiermem.db" }
```

Remote Streamable HTTP:

```toml
[mcp_servers.tiermem]
url = "https://mem.example.com/mcp"
bearer_token_env_var = "TIERMEM_TOKEN"
```

Codex expands `bearer_token_env_var` from its own environment, so the token is
never written into `config.toml`.

## Bridge rules

Append to `AGENTS.md` (see the shared block in
[README.md](./README.md#shared-bridge-rules)).

## Pack

```bash
tiermem pack --project demo --query "current task" --agent codex
```

## License

MIT + No-Claude Exception (`LicenseRef-MIT-No-Claude`). Claude Code is not a
supported client.
