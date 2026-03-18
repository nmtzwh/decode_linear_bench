# mini_decode Project Context

## Project Overview
**mini_decode** is a C++ bandwidth analysis suite designed for benchmarking BFloat16 narrow-GEMM (decode-stage linear ops) on AArch64 using the SVE2 (Scalable Vector Extension 2) instruction set. It provides implementations of GEMV kernels and matrix pre-packing, along with correctness and performance evaluation tools.

### Key Technologies
- **Language**: C++17
- **Build System**: CMake (≥ 3.20)
- **Compilers**: GCC (≥ 12.3) or Clang (≥ 14) for SVE2 VLA (Vector Length Agnostic) support.
- **Libraries**:
  - **OpenMP**: Parallel execution.
  - **OpenBLAS**: Baseline validation and correctness checking.
  - **Google Benchmark**: Performance measuring.
- **Hardware/Emulation**: Native AArch64, or cross-compilation with `qemu-user`. Uses `numactl` for NUMA bindings.

## Directory Structure
- `src/bench/`: Contains the entry points for the executables (`bandwidth_bench.cpp` for performance, `correctness_test.cpp` for validation).
- `src/kernel/`: Holds the GEMV kernel implementations (naive approach and SVE2 optimized versions).
- `src/pack/`: Includes B-matrix pre-packing logic utilizing SVE2 VLA.
- `src/common/`: Common utilities including types, high-resolution timers, and cache flushing mechanics.
- `scripts/`: Convenience scripts for building the project (`build.sh`) and running cross-compiled binaries on QEMU (`run_qemu.sh`).
- `cmake/`: Contains CMake toolchain files for cross-compilation (e.g., `aarch64-toolchain.cmake`).

## Building and Running

### Building the Project
The project uses a helper script to configure and build via CMake:
- **Native AArch64 Build (Release)**:
  ```bash
  bash scripts/build.sh native Release
  ```
- **Cross-compile on x86 for AArch64 (Release)**:
  ```bash
  bash scripts/build.sh cross Release
  ```

### Running Tests and Benchmarks
Binaries are placed in the `build/` directory.
- **Correctness Test**:
  ```bash
  ./build/correctness_test
  ```
- **Bandwidth Benchmark**:
  For accurate measurements, it is recommended to bind to a specific NUMA node and set the number of OpenMP threads:
  ```bash
  OMP_NUM_THREADS=32 numactl --cpunodebind=0 --membind=0 ./build/bandwidth_bench --benchmark_format=console
  ```
- **Cross-Validation with QEMU**:
  If cross-compiling on x86, you can test correctness using the provided QEMU script:
  ```bash
  bash scripts/run_qemu.sh
  ```

## Development Conventions
- **C++ Standard**: C++17 is required.
- **Optimization**: SVE2 kernels are heavily optimized relying on `-march=armv9-a+sve2`, `-O3`, `-funroll-loops`, and `-ffast-math`.
- **Formatting**: The project relies on standard CMake layout conventions.
- **Benchmarking**: To test theoretical efficiency, provide the environment variable `MINI_DECODE_PEAK_BW` (in GB/s) to the benchmark runner.
