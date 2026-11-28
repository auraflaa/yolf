#!/bin/sh
# Run as root long enough to repair ownership of a bind-mounted weights
# directory, then drop to the unprivileged runtime user.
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
