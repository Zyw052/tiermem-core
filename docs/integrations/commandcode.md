# CommandCode CLI

Generate with `tiermem init commandcode` (add `--transport http --url
<endpoint>` for a remote server).

## Config

- User: `~/.commandcode/mcp.json`
- Project: `.commandcode/mcp.json`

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

If your build does not expand `${TIERMEM_TOKEN}`, replace it with the literal
token at rest with mode `600`; never commit it.

## Bridge rules

Append to `AGENTS.md` (see the shared block in
[README.md](./README.md#shared-bridge-rules)).

## Pack

```bash
tiermem pack --project demo --query "current task" --agent commandcode
```

## License

MIT + No-Claude Exception (`LicenseRef-MIT-No-Claude`). Claude Code is not a
supported client.
