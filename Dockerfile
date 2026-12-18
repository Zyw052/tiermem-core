FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TIERMEM_DATA_DIR=/data \
    TIERMEM_DB_PATH=/data/tiermem.db \
    TIERMEM_HOST=0.0.0.0 \
    TIERMEM_PORT=8421 \
    TIERMEM_ALLOW_LOCALHOST=false

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && groupadd --system tiermem \
    && useradd --system --gid tiermem --home-dir /data --shell /usr/sbin/nologin tiermem \
    && mkdir -p /data \
    && chown -R tiermem:tiermem /data \
    && chmod 700 /data

USER tiermem

VOLUME ["/data"]
EXPOSE 8421

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('TIERMEM_PORT') or '8421'; urllib.request.urlopen('http://127.0.0.1:' + str(port) + '/healthz', timeout=3)" || exit 1

CMD ["/bin/sh", "-c", "exec tiermem-mcp --host 0.0.0.0 --port \"${PORT:-${TIERMEM_PORT:-8421}}\""]
