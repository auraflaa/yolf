# ==============================================================================
# YOLF Standalone Deployment Container (PyPI-backed, zero repo coupling)
# ==============================================================================
# Build anywhere without cloning the repository:
#   CPU (Windows / macOS / Linux):
#     docker build -t priyangshuxmukherjee/yolf:cpu .
#   Specific version:
#     docker build --build-arg YOLF_VERSION=1.0.0 -t priyangshuxmukherjee/yolf:1.0.0 .
FROM python:3.11-slim-bookworm

ARG YOLF_VERSION=""
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

LABEL maintainer="YOLF Authors"
LABEL description="YOLF Adaptive High-Resolution Object Detection - Standalone Inference Server"
LABEL org.opencontainers.image.title="YOLF Inference Server"
LABEL org.opencontainers.image.description="YOLF Adaptive High-Resolution Object Detection - Standalone Inference Server"
LABEL org.opencontainers.image.source="https://github.com/auraflaa/yolf"
LABEL org.opencontainers.image.licenses="PolyForm-Noncommercial-1.0.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    YOLF_WEIGHTS_DIR=/app/weights \
    YOLF_SERVER_PORT=5000 \
    YOLF_SERVER_HOST=0.0.0.0 \
    YOLF_VARIANT=base \
    YOLF_DEVICE=cpu \
    YOLF_SERVER_RATE_LIMIT=120 \
    YOLF_LOG_TO_FILE=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    gosu \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python -m pip install --upgrade pip \
    && python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL}" \
    && if [ -n "${YOLF_VERSION}" ]; then \
         python -m pip install "yolf[detect,server]==${YOLF_VERSION}"; \
       else \
         python -m pip install "yolf[detect,server]"; \
       fi

RUN cat <<'EOF' > /app/wsgi.py
from yolf.server import create_app

app = create_app()
EOF

RUN cat <<'EOF' > /app/entrypoint.sh
#!/bin/sh
set -e

if [ -z "${YOLF_MODEL:-}" ]; then
    echo "YOLF_MODEL is required. Set it to a checkpoint path, a supported model name, or a mounted weights file." >&2
    exit 1
fi

if [ "$(id -u)" = "0" ]; then
    if [ -d /app/weights ] && [ -w /app/weights ]; then
        chown -R yolf:yolf /app/weights || true
    fi
    exec gosu yolf "$@"
fi

exec "$@"
EOF

RUN useradd --create-home --uid 10001 yolf \
    && mkdir -p /app/weights \
    && chown -R yolf:yolf /app \
    && chmod 755 /app/entrypoint.sh

VOLUME ["/app/weights"]
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${YOLF_SERVER_PORT:-5000}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/sh", "-c", "exec gunicorn --chdir /app --bind 0.0.0.0:${YOLF_SERVER_PORT:-5000} --workers 1 --threads ${YOLF_SERVER_THREADS:-4} --timeout ${YOLF_SERVER_TIMEOUT:-300} --access-logfile - --error-logfile - wsgi:app"]
