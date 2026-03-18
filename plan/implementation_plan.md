# LLM Decode Linear Bandwidth Analysis — Implementation Plan

## Goal

Build a C++ benchmark and micro-kernel suite that measures and maximizes CPU memory bandwidth utilization for **GEMV/narrow-GEMM** operations (M=1–16, N/K=1024–8192, BFloat16) on AArch64 SVE2 platforms, with correctness validation on x86 via QEMU.

---

## Design Decisions (Resolved)

| # | Decision | Resolution |
|---|----------|------------|
| 1 | **B-matrix layout** | A and B both row-major input. B prepacked into any optimal layout. |
| 2 | **SVE vector lengths** | VLA code; QEMU correctness tested at **SVE-128, SVE-256, and SVE-512**. |
| 3 | **Google Benchmark** | Via CMake `FetchContent`. |
| 4 | **QEMU scope** | Correctness only (small sizes). Full benchmarks on real hardware. |
| 5 | **Reference impl** | **OpenBLAS** `cblas_sgemm` (with BF16→FP32 upcast inputs) as golden reference. |
| 6 | **NUMA binding** | Use **`numactl`** externally (not programmatic). NUMA node as CLI parameter, default 0. |
| 7 | **Output format** | **FP32** accumulation and output. |

---

## Proposed Architecture

```
mini_decode/
├── CMakeLists.txt              # Top-level CMake (C++17, OpenMP, SVE2, OpenBLAS)
├── cmake/
│   └── aarch64-toolchain.cmake # Cross-compilation toolchain file
├── plan/
│   └── initial_thought.md      # (existing)
├── src/
│   ├── common/
│   │   ├── types.h             # BFloat16 type, conversion helpers
│   │   ├── timer.h             # High-resolution timer wrapper
│   │   └── cache_utils.h       # Cache flush / memory barrier utilities
│   ├── pack/
│   │   ├── pack.h              # B-matrix pre-pack interface
│   │   └── pack_sve.cpp        # SVE2 VLA pre-pack implementation
│   ├── kernel/
│   │   ├── gemv_kernel.h       # Kernel interface (function pointer table)
│   │   ├── gemv_naive.cpp      # Scalar reference kernel (simple validation)
│   │   └── gemv_sve.cpp        # SVE2 VLA optimized kernel
│   └── bench/
│       ├── bandwidth_bench.cpp  # Google Benchmark harness
│       └── correctness_test.cpp # Correctness vs OpenBLAS (QEMU-friendly)
├── scripts/
│   ├── build.sh                # Build script (native + cross-compile)
│   └── run_qemu.sh             # QEMU wrapper (SVE-128/256/512)
└── docs/
    └── design.md               # Detailed design notes (generated later)
```

---

## Proposed Changes

### 1. Build System

#### [NEW] [CMakeLists.txt](file:///Ubuntu/home/tom/workspace/mini_decode/CMakeLists.txt)

- CMake 3.20+, C++17 standard.
- Detect AArch64 and add SVE2 compiler flags (`-march=armv9-a+sve2`, `-msve-vector-bits=scalable`).
- Find and link **OpenMP** and **OpenBLAS** (`find_package(BLAS)`).
- Fetch Google Benchmark via `FetchContent`.
- Define two targets:
  - `bandwidth_bench` — the benchmark executable.
  - `correctness_test` — a lightweight correctness checker (links OpenBLAS).
- Cross-compilation support via `cmake/aarch64-toolchain.cmake`.

---

### 2. Common Utilities

#### [NEW] [types.h](file:///Ubuntu/home/tom/workspace/mini_decode/src/common/types.h)

- `bfloat16_t` type alias (`__bf16` on GCC ≥ 12.3 on AArch64, or a `uint16_t`-based struct fallback).
- `bf16_to_f32()` / `f32_to_bf16()` conversion functions.
- Matrix descriptor struct: `{void* data, int rows, int cols, int stride}`.

#### [NEW] [timer.h](file:///Ubuntu/home/tom/workspace/mini_decode/src/common/timer.h)

- Thin wrapper around `std::chrono::high_resolution_clock`.
- `start()` / `stop()` / `elapsed_ns()` / `bandwidth_gbps(size_t bytes)`.

#### [NEW] [cache_utils.h](file:///Ubuntu/home/tom/workspace/mini_decode/src/common/cache_utils.h)

- `flush_cache(void* ptr, size_t bytes)` — issues `dc civac` (AArch64) or `_mm_clflush` (x86 fallback) per cache line.
- `memory_barrier()` — `__sync_synchronize()`.

> [!NOTE]
> NUMA binding handled externally via `numactl --cpunodebind=N --membind=N ./bandwidth_bench`.
> No programmatic NUMA utilities needed; the scripts will wrap invocations with `numactl`.

---

### 3. B-Matrix Pre-packing

#### [NEW] [pack.h](file:///Ubuntu/home/tom/workspace/mini_decode/src/pack/pack.h)

- `void prepack_b(const bfloat16_t* B_src, bfloat16_t* B_packed, int K, int N, int sve_vl_bytes)`.
- Tiling strategy: partition N into register-tile-width strips (e.g., 2×VL or 4×VL wide), interleave K rows within each strip for sequential streaming.

#### [NEW] [pack_sve.cpp](file:///Ubuntu/home/tom/workspace/mini_decode/src/pack/pack_sve.cpp)

- SVE2 VLA implementation of `prepack_b`.
- Uses `svld1_bf16` / `svst1_bf16` for vectorized reordering.

---

### 4. GEMV / Narrow-GEMM Kernels

#### [NEW] [gemv_kernel.h](file:///Ubuntu/home/tom/workspace/mini_decode/src/kernel/gemv_kernel.h)

- Kernel function signature: `void gemv_kernel(const bfloat16_t* A, const bfloat16_t* B_packed, float* C, int M, int N, int K, int num_threads)`.
- Kernel registry: `get_kernel(KernelType)` → function pointer.

#### [NEW] [gemv_naive.cpp](file:///Ubuntu/home/tom/workspace/mini_decode/src/kernel/gemv_naive.cpp)

- Scalar triple-loop reference implementation.
- Accumulates in FP32 for quick sanity checks.
- No OpenMP, no SIMD — simple baseline (not the golden reference).

#### [NEW] [gemv_sve.cpp](file:///Ubuntu/home/tom/workspace/mini_decode/src/kernel/gemv_sve.cpp)

- **Parallelization**: OpenMP over N-dimension tiles (each thread handles a contiguous slice of N).
- **Register tiling**: Each thread processes `Nr` columns (2–4 × VL) per micro-tile; loop over K with `Kr` unroll depth (4–8 iterations).
- **SVE2 intrinsics**: `svbfmmla` (if available, BF16 matrix multiply) or `svbfdot` for BF16→FP32 dot products. Fallback: `svmla` with widening.
- **Prefetching**: `svprfw(SV_PLDL1STRM, ...)` or `__builtin_prefetch` to keep the memory pipe saturated.
- **Accumulation**: FP32 SVE registers; final store as FP32.

---

### 5. Benchmark Harness

#### [NEW] [bandwidth_bench.cpp](file:///Ubuntu/home/tom/workspace/mini_decode/src/bench/bandwidth_bench.cpp)

- Uses Google Benchmark.
- Parameters: M ∈ {1, 2, 4, 8, 16}, N ∈ {1024, 2048, 4096, 8192}, K ∈ {1024, 2048, 4096, 8192}.
- Each iteration:
  1. Flush the B matrix from all cache levels.
  2. Memory barrier.
  3. Run the kernel.
  4. Record time and compute bandwidth = `sizeof(B) / time`.
- Reports: GB/s achieved vs. theoretical peak (user supplies peak BW as a command-line arg).

#### [NEW] [correctness_test.cpp](file:///Ubuntu/home/tom/workspace/mini_decode/src/bench/correctness_test.cpp)

- Compares SVE kernel output vs. **OpenBLAS `cblas_sgemm`** (inputs upcast to FP32).
- Also compares naive kernel vs. OpenBLAS for cross-validation.
- Tolerance: element-wise relative error < 1e-2 (BF16 has ~7-bit mantissa).
- Designed to run under QEMU (small sizes only, no benchmark timing).

---

### 6. Build & Run Scripts

#### [NEW] [build.sh](file:///Ubuntu/home/tom/workspace/mini_decode/scripts/build.sh)

- Native AArch64 build: `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.
- Cross-compile variant: uses `aarch64-linux-gnu-g++` toolchain.

#### [NEW] [run_qemu.sh](file:///Ubuntu/home/tom/workspace/mini_decode/scripts/run_qemu.sh)

- Runs correctness tests at **3 SVE vector lengths**:
  - `qemu-aarch64 -cpu max,sve128=on  ./build/correctness_test`
  - `qemu-aarch64 -cpu max,sve256=on  ./build/correctness_test`
  - `qemu-aarch64 -cpu max,sve512=on  ./build/correctness_test`
- Validates correctness on x86 host via QEMU emulation.

---

## Verification Plan

### Automated Tests

1. **Correctness test (QEMU on x86)**
   ```bash
   # From project root
   cd scripts && bash build.sh cross   # cross-compile for aarch64
   bash run_qemu.sh                     # run correctness_test under QEMU
   # Expected: all test cases PASS with relative error < 1e-2
   ```

2. **Correctness test (native AArch64)**
   ```bash
   cd scripts && bash build.sh native
   ./build/correctness_test
   # Expected: all test cases PASS
   ```

3. **Benchmark (native AArch64 only)**
   ```bash
   ./build/bandwidth_bench --benchmark_format=console
   # Expected: prints GB/s for each (M, N, K) combination
   ```

### Manual Verification

- **You (the user)** run the benchmark on your target AArch64 hardware and compare the reported GB/s against the theoretical memory bandwidth of your system (e.g., DDR5-4800 → ~38.4 GB/s per channel). I cannot verify this automatically since it requires real hardware.
- If bandwidth utilization is below 80% of theoretical, we iterate on kernel optimizations (prefetch distance, tile sizes, etc.).

---

## Implementation Order

| Phase | Description | Deliverables |
|-------|-------------|-------------|
| **Phase 1** | Build system + common utilities | `CMakeLists.txt`, toolchain file, `types.h`, `timer.h`, `cache_utils.h` |
| **Phase 2** | Naive reference kernel + OpenBLAS correctness test | `gemv_naive.cpp`, `correctness_test.cpp` |
| **Phase 3** | B-matrix pre-packing | `pack.h`, `pack_sve.cpp` |
| **Phase 4** | SVE2 optimized kernel | `gemv_sve.cpp` |
| **Phase 5** | Benchmark harness | `bandwidth_bench.cpp` |
| **Phase 6** | Scripts + QEMU validation (SVE-128/256/512) | `build.sh`, `run_qemu.sh` |
