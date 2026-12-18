# Contributing to TierMem Core

Thanks for helping improve TierMem Core.

## Development setup

```bash
git clone https://github.com/Zyw052/tiermem-core.git
cd tiermem-core
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/pip install ruff
```

## Local checks

Run the same checks as CI before opening a pull request:

```bash
.venv/bin/ruff check src tests scripts
.venv/bin/python -m pytest -q
```

## Guidelines

- Keep the project standalone and dependency-light: a single SQLite database, no external vector database or frontend build chain.
- Never commit credentials, databases, personal paths, or private data. Use generic placeholders such as `example.com` and `change-me` in docs and tests.
- Keep tests fully isolated: temporary SQLite files, in-process ASGI/loopback servers, and mocked HTTP transports. Do not call external services or gateways from tests.
- Preserve bi-temporal semantics: never hard-delete history; supersede active rows with `valid_until`.
- Guardrails stay pinned first in compiled context and are never truncated.
- Add or update tests for behavior changes and keep `README.md`, `README_CN.md` and `README.en.md` consistent.
- Use clear commit messages describing the why, and keep pull requests focused.

## Reporting issues

When filing an issue, include the Python version, deployment mode (stdio, HTTP, Docker), reproduction steps, and relevant logs with secrets redacted.

## License

By contributing, you agree that your contributions are licensed under the MIT License.
