#!/usr/bin/env bash
# Sets Krater up on Linux: Python venv with server packages inside this folder, then builds the engine.
#   ./krater/install.sh [--python PATH] [--rocm DIR] [--arch gfx1100] [--jobs N]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=""
BUILD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --rocm|--arch|--jobs|-j) BUILD_ARGS+=("$1" "$2"); shift 2 ;;
        -h|--help)
            sed -n '2,3p' "$0" | sed 's/^# *//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$PYTHON_BIN" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        echo "Krater needs 64-bit Python 3.12 or newer. Install python3 or pass --python PATH." >&2
        exit 1
    fi
fi

"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) and sys.maxsize > 2**32 else 1)' || {
    echo "Krater needs 64-bit Python 3.12 or newer (got $("$PYTHON_BIN" --version 2>&1))." >&2
    exit 1
}

echo "== 1/2  Server packages in $REPO/.venv"
if [[ ! -x "$REPO/.venv/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$REPO/.venv"
fi
"$REPO/.venv/bin/python" -m pip install --upgrade pip
"$REPO/.venv/bin/python" -m pip install -r "$REPO/requirements.txt" "huggingface_hub==2.8.0"

echo "== 2/2  Building the engine"
"$REPO/krater/build.sh" "${BUILD_ARGS[@]}"

echo
echo "Done. Next: .venv/bin/python krater/models.py qwen4"
