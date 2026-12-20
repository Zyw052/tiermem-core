"""Console entry point: ``tiermem`` / ``tiermem-mcp`` or ``python -m tiermem``."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

import uvicorn

from .config import Config, validate_single_worker
from .server import create_app


def _run_stdio(config: Config) -> None:
    application = create_app(config)

    async def _serve() -> None:
        try:
            await application.tiermem.mcp.run_stdio_async()
        finally:
            await application.tiermem.ashutdown()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:  # pragma: no cover - interactive interrupt
        pass


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] in {"init", "pack"}:
        from .cli import main_init, main_pack

        code = main_init(argv[1:]) if argv[0] == "init" else main_pack(argv[1:])
        raise SystemExit(code)

    parser = argparse.ArgumentParser(description="tiermem-core MCP server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--workers",
        default=None,
        help="HTTP worker count; only 1 is supported (WEB_CONCURRENCY is also checked)",
    )
    parser.add_argument(
        "--transport",
        choices=["http", "streamable-http", "sse", "stdio"],
        default="http",
        help="stdio runs a local MCP server over stdin/stdout; http serves /mcp, /sse and the REST/Web UI",
    )
    args = parser.parse_args()
    try:
        validate_single_worker(
            args.workers if args.workers is not None else os.environ.get("WEB_CONCURRENCY", 1)
        )
    except ValueError as exc:
        parser.error(str(exc))

    config = Config.load(data_dir=args.data_dir)
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port
    if args.transport == "stdio":
        _run_stdio(config)
        return
    uvicorn.run(
        create_app(config),
        host=config.host,
        port=config.port,
        log_level="info",
        workers=1,
    )


if __name__ == "__main__":
    main()
