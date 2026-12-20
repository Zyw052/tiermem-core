# DeepSeek Harness (dsh)

Generate with `tiermem init dsh`.

dsh composes a profile from bundle patch layers plus your user patch layer at
`$DSH_HOME/cordis.patch.yml` (default `~/.dsh/cordis.patch.yml`). The
`mcp-manager` row owns `servers`; web / tui / sdk profiles already mount it.

## Interactive / web / tui profiles

```yaml
# ~/.dsh/cordis.patch.yml — user patch layer.
- id: mcp-manager
  config:
    servers:
      tiermem:
        transport: stdio
        command: uvx
        args:
          - "--from"
          - "git+https://github.com/Zyw052/tiermem-core.git"
          - "tiermem-mcp"
          - "--transport"
          - "stdio"
        env:
          TIERMEM_DB_PATH: "/home/you/.tiermem/tiermem.db"
        enabled: true
```

Remote Streamable HTTP uses `transport: streamable-http` with `url` and
`headers` instead of `command` / `args`:

```yaml
        transport: streamable-http
        url: "https://mem.example.com/mcp"
        headers:
          Authorization: "Bearer ${TIERMEM_TOKEN}"
```

## Headless profile

The headless bundle does not mount `mcp-manager`, so add an insert row instead
of an id override (or pass it with `dsh headless --patch ./tiermem.patch.yml`):

```yaml
- insert:
    - id: mcp-manager
      name: '@deepseek-ai/dsh-mcp-manager'
      config:
        servers:
          tiermem:
            transport: stdio
            command: uvx
            args:
              - "--from"
              - "git+https://github.com/Zyw052/tiermem-core.git"
              - "tiermem-mcp"
              - "--transport"
              - "stdio"
            env:
              TIERMEM_DB_PATH: "/home/you/.tiermem/tiermem.db"
            enabled: true
```

## Bridge rules

Append to `AGENTS.md` (see the shared block in
[README.md](./README.md#shared-bridge-rules)).

## Pack

```bash
tiermem pack --project demo --query "current task" --agent dsh
```

## License

MIT + No-Claude Exception (`LicenseRef-MIT-No-Claude`). Claude Code is not a
supported client.
