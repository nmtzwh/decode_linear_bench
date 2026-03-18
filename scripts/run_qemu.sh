#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_qemu.sh — Correctness validation under QEMU at SVE-128/256/512
# ---------------------------------------------------------------------------
#
# Usage:
#   bash scripts/run_qemu.sh [path/to/correctness_test]
#
# Prerequisites:
#   qemu-user (apt install qemu-user)
#   cross-compiled correctness_test (run build.sh cross first)
#
# The binary must be cross-compiled for AArch64 before running this script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BINARY="${1:-$PROJECT_ROOT/build/correctness_test}"

if [[ ! -f "$BINARY" ]]; then
    echo "ERROR: Binary not found: $BINARY"
    echo "       Run:  bash scripts/build.sh cross"
    exit 1
fi

echo "============================================================"
echo " QEMU Correctness Validation"
echo " Binary: $BINARY"
echo "============================================================"
echo ""

# Use small test set to keep QEMU runs fast
export MINI_DECODE_SIZES=small

overall_pass=true

for VL in 128 256 512; do
    echo "------------------------------------------------------------"
    echo " SVE-${VL} bit vector length"
    echo "------------------------------------------------------------"

    # Build qemu CPU string: sve<vl>=on for all VLs up to the target
    # qemu-aarch64 -cpu max,sve<N>=on enables SVE with vector length N bits
    CPU_ARG="max,sve${VL}=on"
    # Explicitly disable larger VLs if needed (qemu default may enable all)
    # For simplicity we only set the target VL:
    if qemu-aarch64 -cpu "$CPU_ARG" "$BINARY"; then
        echo "  => SVE-${VL}: PASS"
    else
        echo "  => SVE-${VL}: FAIL"
        overall_pass=false
    fi
    echo ""
done

echo "============================================================"
if $overall_pass; then
    echo " All QEMU correctness tests PASSED."
    exit 0
else
    echo " One or more QEMU correctness tests FAILED."
    exit 1
fi
