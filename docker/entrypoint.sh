#!/bin/sh
# Run as root long enough to repair ownership of a bind-mounted weights
# directory, then drop to the unprivileged runtime user.
set -e

if [ -d /app/weights ]; then
    chown -R yolf:yolf /app/weights || true
fi

exec gosu yolf "$@"
