#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

if [[ ! -x "$REPO_DIR/.venv/bin/python" ]]; then
    echo "ERROR: Missing $REPO_DIR/.venv/bin/python" >&2
    exit 1
fi

exec "$REPO_DIR/.venv/bin/python" -u -m robot.alpha_chess_live "$@"
