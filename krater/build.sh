#!/usr/bin/env bash
# Builds the Krater engine (bin/basalt) on Linux with ROCm/HIP for the RX 7900 XTX (gfx1100).
#   ./krater/build.sh [--rocm DIR] [--arch gfx1100] [--jobs N] [--targets basalt,basalt-device] [--configure-only]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM_DIR="${ROCM_PATH:-}"
ARCH="gfx1100"
JOBS="$(nproc 2>/dev/null || echo 12)"
TARGETS=("basalt" "basalt-device")
CONFIGURE_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rocm)           ROCM_DIR="$2"; shift 2 ;;
        --arch)           ARCH="$2"; shift 2 ;;
        --jobs|-j)        JOBS="$2"; shift 2 ;;
        --targets)        IFS=',' read -r -a TARGETS <<< "$2"; shift 2 ;;
        --configure-only) CONFIGURE_ONLY=1; shift ;;
        -h|--help)
            sed -n '2,3p' "$0" | sed 's/^# *//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

for tool in cmake ninja; do
    command -v "$tool" >/dev/null 2>&1 || { echo "Missing required tool: $tool" >&2; exit 1; }
done

# Auto-detect ROCm root
if [[ -z "$ROCM_DIR" ]]; then
    if [[ -d /opt/rocm ]]; then
        ROCM_DIR="/opt/rocm"
    elif command -v hipconfig >/dev/null 2>&1; then
        ROCM_DIR="$(hipconfig -R)"
    elif [[ -d /usr/lib64/rocm/llvm/bin ]]; then
        ROCM_DIR="/usr"
    else
        echo "Could not find ROCm. Install ROCm or pass --rocm DIR." >&2
        exit 1
    fi
fi

# Auto-detect ROCm LLVM clang/clang++
LLVM_BIN=""
for candidate in \
    "$ROCM_DIR/llvm/bin" \
    "$ROCM_DIR/lib/llvm/bin" \
    "$ROCM_DIR/lib64/rocm/llvm/bin" \
    "$ROCM_DIR/lib/rocm/llvm/bin" \
    /usr/lib64/rocm/llvm/bin \
    /usr/lib/rocm/llvm/bin; do
    if [[ -x "$candidate/clang++" ]]; then
        LLVM_BIN="$candidate"
        break
    fi
done
if [[ -z "$LLVM_BIN" ]]; then
    echo "Could not find ROCm clang++ under $ROCM_DIR. Install rocm-clang / rocm-llvm." >&2
    exit 1
fi

# Check for hipCUB / rocPRIM headers (system or local fallback in .rocm-headers/usr/include)
EXTRA_INC=""
if [[ ! -f "$ROCM_DIR/include/hipcub/block/block_merge_sort.hpp" && ! -f "/usr/include/hipcub/block/block_merge_sort.hpp" ]]; then
    if [[ -f "$REPO/.rocm-headers/usr/include/hipcub/block/block_merge_sort.hpp" ]]; then
        EXTRA_INC="$REPO/.rocm-headers/usr/include"
    else
        echo "Missing hipCUB / rocPRIM headers (hipcub/block/block_merge_sort.hpp)." >&2
        echo "Install them with your package manager, e.g.:" >&2
        echo "  Fedora: sudo dnf install hipcub-devel rocprim-devel" >&2
        echo "  Ubuntu: sudo apt install libhipcub-dev librocprim-dev" >&2
        echo "  Arch:   sudo pacman -S hipcub rocprim" >&2
        exit 1
    fi
fi

export ROCM_PATH="$ROCM_DIR"
export HIP_PLATFORM="amd"
if [[ -n "$EXTRA_INC" ]]; then
    export CPATH="${EXTRA_INC}${CPATH:+:$CPATH}"
fi

BUILD_DIR="$REPO/build"
CMAKE_ARGS=(
    -S "$REPO"
    -B "$BUILD_DIR"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_TESTING=ON
    -DBASALT_BACKEND=HIP
    -DBASALT_MODELS=all
    -DBASALT_HIP_ARCHES="$ARCH"
    -DCMAKE_HIP_ARCHITECTURES="$ARCH"
    -DHIP_PLATFORM=amd
    -DCMAKE_HIP_PLATFORM=amd
    -DCMAKE_C_COMPILER="$LLVM_BIN/clang"
    -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++"
    -DCMAKE_HIP_COMPILER="$LLVM_BIN/clang++"
)

echo "Configuring Krater (ROCm: $ROCM_DIR, LLVM: $LLVM_BIN, arch: $ARCH)..."
cmake "${CMAKE_ARGS[@]}"

if [[ "$CONFIGURE_ONLY" -eq 1 ]]; then
    exit 0
fi

echo "Building targets: ${TARGETS[*]} (jobs: $JOBS)..."
cmake --build "$BUILD_DIR" -j "$JOBS" --target "${TARGETS[@]}"
echo "Built: ${TARGETS[*]} -> $REPO/bin/"
