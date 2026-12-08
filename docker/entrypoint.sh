#!/bin/sh
# Run as root long enough to repair ownership of a bind-mounted weights
# directory, then drop to the unprivileged runtime user.
set -e

if [ -z "$(printf '%s' "${YOLF_MODEL:-}" | tr -d '[:space:]')" ]; then
    echo "YOLF_MODEL is required. Set it to a checkpoint path, a supported model name, or a mounted weights file." >&2
    exit 1
fi

WEIGHTS_DIR="${YOLF_WEIGHTS_DIR:-/app/weights}"
if [ "$(id -u)" = "0" ]; then
    if [ -d "$WEIGHTS_DIR" ] && ! gosu yolf test -w "$WEIGHTS_DIR"; then
        chown -R yolf:yolf "$WEIGHTS_DIR" || true
    fi
    exec gosu yolf "$@"
fi

exec "$@"
