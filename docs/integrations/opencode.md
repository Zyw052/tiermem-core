# OpenCode

Generate with `tiermem init opencode` (add `--transport http --url <endpoint>`
for a remote server).

## Config

- Project: `opencode.json` in the repository root
- Global: `~/.config/opencode/opencode.json`

Local stdio:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "tiermem": {
      "type": "local",
      "command": [
        "uvx",
        "--from",
        "git+https://github.com/Zyw052/tiermem-core.git",
        "tiermem-mcp",
        "--transport",
        "stdio"
      ],
      "environment": {
        "TIERMEM_DB_PATH": "/home/you/.tiermem/tiermem.db"
      },
      "enabled": true
    }
  }
}
```

Remote Streamable HTTP:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "tiermem": {
      "type": "remote",
      "url": "https://mem.example.com/mcp",
      "headers": {
        "Authorization": "Bearer {env:TIERMEM_TOKEN}"
      },
      "enabled": true
    }
  }
}
```

After the PyPI release, replace the `git+https://...` argument with
`tiermem-core`.

## Bridge rules

Append to `AGENTS.md` (see the shared block in
[README.md](./README.md#shared-bridge-rules)).

## Pack

```bash
tiermem pack --project demo --query "current task" --agent opencode
```

## License

MIT + No-Claude Exception (`LicenseRef-MIT-No-Claude`). Claude Code is not a
supported client.
