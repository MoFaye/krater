#!/usr/bin/env bash
# Starts the Krater server in this terminal. Stop it with ./krater/stop.sh from another one.
#   ./krater/start.sh [--config FILE] [--device N] [--arch gfx1100]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$REPO/krater/config.json"
DEVICE=-1
ARCH="gfx1100"

EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --arch)   ARCH="$2"; shift 2 ;;
        --)       shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help)
            sed -n '2,3p' "$0" | sed 's/^# *//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

EXE="$REPO/bin/basalt"
if [[ ! -x "$EXE" ]]; then
    echo "$EXE is missing. Run ./krater/install.sh (or ./krater/build.sh) first." >&2
    exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "$CONFIG is missing. Run .venv/bin/python krater/models.py first." >&2
    exit 1
fi

# HIP counts every AMD GPU, and a Ryzen iGPU can appear alongside the dGPU.
# Pick the first matching gfx1100 GPU unless --device was explicitly provided.
if [[ "$DEVICE" -lt 0 ]]; then
    unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES || true
    if command -v rocminfo >/dev/null 2>&1; then
        DEVICE="$(rocminfo | awk -v arch="$ARCH" '
            /^Agent [0-9]+/ { name=""; next }
            /^  Name:[[:space:]]+/ { name=$2; next }
            /Device Type:[[:space:]]+GPU/ {
                if (name == arch) { print idx + 0; exit }
                idx++
            }
        ')"
        DEVICE="${DEVICE:- -1}"
    fi
    if [[ "$DEVICE" -lt 0 ]]; then
        echo "Could not find a $ARCH GPU via rocminfo. Pass --device N explicitly." >&2
        exit 1
    fi
fi

PYTHON_BIN="$REPO/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

export HIP_VISIBLE_DEVICES="$DEVICE"
# Krater's busy-spin wait works around Windows WDDM wake-up latency; on Linux ROCm it can hit 2 s stalls.
export BASALT_KRATER_SPIN="${BASALT_KRATER_SPIN:-0}"
cd "$REPO"
echo "Krater on HIP device $DEVICE ($ARCH). Models load on their first request."
exec "$EXE" serve --config "$CONFIG" --python "$PYTHON_BIN" "${EXTRA_ARGS[@]}"
