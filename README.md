# mini_decode

Bandwidth analysis suite for BFloat16 narrow-GEMM (decode-stage linear ops) on AArch64 SVE2.

## Requirements

| Tool | Version |
|------|---------|
| GCC | ≥ 12.3 |
| CMake | ≥ 3.20 |
| OpenBLAS | system (`libopenblas-dev`) |
| OpenMP | bundled with GCC |
| qemu-user | for cross-validation on x86 |
| numactl | for NUMA binding on AArch64 hardware |

## Quick Start

```bash
# 1. Native AArch64 build
bash scripts/build.sh native Release

# 2. Correctness test (native)
./build/correctness_test

# 3. Bandwidth benchmark (single NUMA node, 32 threads)
OMP_NUM_THREADS=32 numactl --cpunodebind=0 --membind=0 \
    ./build/bandwidth_bench --benchmark_format=console

# 4. Cross-compile on x86 + QEMU correctness (optional)
bash scripts/build.sh cross Release
bash scripts/run_qemu.sh
```

## Measuring Efficiency

```bash
# Provide your system's theoretical peak DRAM bandwidth (GB/s)
# e.g. DDR5-4800 dual-channel ≈ 76.8 GB/s
MINI_DECODE_PEAK_BW=76.8 OMP_NUM_THREADS=32 \
    numactl --cpunodebind=0 --membind=0 \
    ./build/bandwidth_bench
```

## Project Structure

```
src/common/      — types, timer, cache flush utilities
src/pack/        — B-matrix pre-packing (SVE2 VLA)
src/kernel/      — GEMV kernels (naive + SVE2)
src/bench/       — benchmark harness + correctness test
scripts/         — build and QEMU validation scripts
cmake/           — cross-compilation toolchain file
```
