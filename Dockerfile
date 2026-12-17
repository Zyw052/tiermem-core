FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TIERMEM_DATA_DIR=/data \
    TIERMEM_DB_PATH=/data/tiermem.db \
    TIERMEM_HOST=0.0.0.0 \
    TIERMEM_PORT=8421

WORKDIR /app
COPY pyproject.toml README.md ./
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
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8421/healthz', timeout=3)" || exit 1

CMD ["tiermem-mcp"]
