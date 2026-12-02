# Multi-stage Dockerfile: compiles C++17 HNSW pybind11 extension, then packages slim runtime
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential g++ libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml setup.py README.md ./
COPY cpp/ ./cpp/
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip setuptools wheel pybind11 && \
    JOBLENS_PORTABLE_BUILD=1 pip wheel --no-build-isolation --no-deps -w /wheels .

FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /wheels /wheels
COPY pyproject.toml ./
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir /wheels/*.whl "psycopg[binary]>=3.1.0" "redis>=5.0.0" && \
    rm -rf /wheels

ENV JOBLENS_DATABASE_URL="sqlite:////data/joblens.db" \
    JOBLENS_INDEX_PATH="/data/joblens_index.jbln" \
    JOBLENS_EMBEDDER="lexical" \
    JOBLENS_QUANTIZATION="fp32"

RUN mkdir -p /data
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "joblens.api:app", "--host", "0.0.0.0", "--port", "8000"]
