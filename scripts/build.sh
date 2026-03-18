#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# build.sh — Build mini_decode for native AArch64 or cross-compile on x86
# ---------------------------------------------------------------------------
#
# Usage:
#   bash scripts/build.sh [native|cross]  [Release|Debug]
#
# Prerequisites (native):
#   gcc >= 12.3, cmake >= 3.20, libopenblas-dev, numactl
#
# Prerequisites (cross-compile on x86):
#   gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libopenblas-dev:arm64
#   cmake >= 3.20

set -euo pipefail

MODE="${1:-native}"
BUILD_TYPE="${2:-Release}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_ROOT/build"

echo "============================================================"
echo " mini_decode build"
echo "  Mode       : $MODE"
echo "  Build type : $BUILD_TYPE"
echo "  Source     : $PROJECT_ROOT"
echo "  Build dir  : $BUILD_DIR"
echo "============================================================"

case "$MODE" in
    native)
        cmake \
            -S "$PROJECT_ROOT" \
            -B "$BUILD_DIR" \
            -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
        ;;
    cross)
        cmake \
            -S "$PROJECT_ROOT" \
            -B "$BUILD_DIR" \
            -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
            -DCMAKE_TOOLCHAIN_FILE="$PROJECT_ROOT/cmake/aarch64-toolchain.cmake" \
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
        ;;
    *)
        echo "ERROR: unknown mode '$MODE'. Use 'native' or 'cross'." >&2
        exit 1
        ;;
esac

cmake --build "$BUILD_DIR" -j"$(nproc)"

echo ""
echo "Build complete. Binaries in $BUILD_DIR:"
ls -lh "$BUILD_DIR/correctness_test" "$BUILD_DIR/bandwidth_bench" 2>/dev/null || true
