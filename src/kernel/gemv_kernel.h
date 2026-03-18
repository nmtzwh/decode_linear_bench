#pragma once

#include "common/types.h"

// ---------------------------------------------------------------------------
// Kernel interface
// ---------------------------------------------------------------------------
//
// All kernels implement the same signature:
//
//   void kernel(A, B_packed, C, M, N, K, num_threads)
//
// where:
//   A          : [M x K] row-major BFloat16 input matrix (activations)
//   B_packed   : packed BFloat16 weight matrix (opaque layout, see pack.h)
//   C          : [M x N] row-major FP32 output matrix (initialised to 0 by
//                caller before the call)
//   M          : batch size (1–16 for decode)
//   N          : output features
//   K          : input features (reduction dimension)
//   num_threads: number of OpenMP threads to use (0 = use OMP_NUM_THREADS)
//
// Callers are responsible for:
//   1. Pre-packing B into B_packed via prepack_b() (see pack.h).
//   2. Zero-initialising C.

using GemvKernelFn = void(*)(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int               M,
    int               N,
    int               K,
    int               num_threads
);

// ---------------------------------------------------------------------------
// Kernel identifiers
// ---------------------------------------------------------------------------
enum class KernelType {
    NAIVE,   // Scalar triple-loop reference — no SIMD, no OpenMP
    SVE,     // SVE2 VLA kernel with OpenMP parallelism
};

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------
/// Return the function pointer for the requested kernel type.
/// Returns nullptr for unsupported kernels on the current platform.
GemvKernelFn get_kernel(KernelType type);

// ---------------------------------------------------------------------------
// Forward declarations of the actual kernel functions
// ---------------------------------------------------------------------------
void gemv_naive(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int M, int N, int K,
    int num_threads);

void gemv_sve(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int M, int N, int K,
    int num_threads);
