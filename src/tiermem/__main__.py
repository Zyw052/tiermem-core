"""Console entry point: ``tiermem-mcp`` or ``python -m tiermem``."""
from __future__ import annotations

import argparse

import uvicorn

from .config import Config
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="tiermem-core MCP server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    config = Config.load(data_dir=args.data_dir)
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port
    uvicorn.run(
        create_app(config),
        host=config.host,
        port=config.port,
        log_level="info",
        workers=1,
    )


if __name__ == "__main__":
    main()
