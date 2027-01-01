#!/usr/bin/env bash
# Stops the Krater server of this folder. It unloads the model first so open conversations reach the disk cache.
#   ./krater/stop.sh [--port PORT]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,3p' "$0" | sed 's/^# *//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$PORT" -eq 0 ]]; then
    CONFIG="$REPO/krater/config.json"
    if [[ -f "$CONFIG" ]]; then
        PORT="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("server", {}).get("port", 8085))' "$CONFIG" 2>/dev/null || echo 8085)"
    else
        PORT=8085
    fi
fi

if command -v curl >/dev/null 2>&1; then
    curl -sS -m 60 -X POST -H "Content-Type: application/json" -d '{}' "http://127.0.0.1:$PORT/v1/unload" >/dev/null 2>&1 \
        || echo "The server did not answer on port $PORT."
fi

# Stop basalt and any helper python processes launched from this repo (excluding CLI utilities)
COUNT=0
while IFS= read -r pid; do
    [[ -n "$pid" && "$pid" != "$$" ]] || continue
    kill -TERM "$pid" 2>/dev/null && COUNT=$((COUNT + 1)) || true
done < <(pgrep -f "$REPO/(bin/basalt|.venv/bin/python)" 2>/dev/null | while read -r p; do
    cmd="$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)"
    if [[ "$cmd" =~ krater/(models|bench|[a-z0-9_]+_drafter)\.py ]]; then
        continue
    fi
    echo "$p"
done)

echo "Krater stopped ($COUNT process(es))."
