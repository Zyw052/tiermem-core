FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

ENV TIERMEM_DATA_DIR=/data
ENV TIERMEM_DB_PATH=/data/tiermem.db
ENV TIERMEM_HOST=0.0.0.0
ENV TIERMEM_PORT=8421

VOLUME ["/data"]
EXPOSE 8421

CMD ["tiermem-mcp"]
