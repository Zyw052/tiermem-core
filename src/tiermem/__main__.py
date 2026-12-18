"""Console entry point: ``tiermem`` / ``tiermem-mcp`` or ``python -m tiermem``."""
from __future__ import annotations

import argparse
import asyncio

import uvicorn

from .config import Config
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
    parser = argparse.ArgumentParser(description="tiermem-core MCP server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--transport",
        choices=["http", "streamable-http", "sse", "stdio"],
        default="http",
        help="stdio runs a local MCP server over stdin/stdout; http serves /mcp, /sse and the REST/Web UI",
    )
    args = parser.parse_args()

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
