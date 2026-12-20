# CodeBuddy Intl CLI

Generate with `tiermem init codebuddy`.

## Config

- User: `~/.codebuddy.json` (`mcpServers` table)
- Project: `./.mcp.json` (same shape)

Alternatively use the native command:

```bash
codebuddy mcp add tiermem -- uvx --from git+https://github.com/Zyw052/tiermem-core.git tiermem-mcp --transport stdio
```

Local stdio:

```json
{
  "mcpServers": {
    "tiermem": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Zyw052/tiermem-core.git",
        "tiermem-mcp",
        "--transport",
        "stdio"
      ],
      "env": {
        "TIERMEM_DB_PATH": "/home/you/.tiermem/tiermem.db"
      },
      "enabled": true
    }
  }
}
```

Remote HTTP:

```json
{
  "mcpServers": {
    "tiermem": {
      "type": "http",
      "url": "https://mem.example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${TIERMEM_TOKEN}"
      },
      "enabled": true
    }
  }
}
```

## Bridge rules

Append to `CODEBUDDY.md` (see the shared block in
[README.md](./README.md#shared-bridge-rules)).

## Pack

```bash
tiermem pack --project demo --query "current task" --agent codebuddy
```

## License

MIT + No-Claude Exception (`LicenseRef-MIT-No-Claude`). Claude Code is not a
supported client.
