#include "kernel/gemv_kernel.h"
#include "common/types.h"

// ---------------------------------------------------------------------------
// Naive scalar GEMM:  C = A * B
//
// A  : [M x K] row-major BFloat16
// B_packed : [K x N] row-major BFloat16  (no special packing for naive)
// C  : [M x N] row-major FP32 (caller zeroes before calling)
//
// This kernel is intentionally simple:
//   - No SIMD
//   - No OpenMP
//   - No loop reordering beyond the standard i-k-j traversal
// Its sole purpose is to give a well-understood reference output for the
// correctness_test, which compares against OpenBLAS.
// ---------------------------------------------------------------------------
void gemv_naive(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,   // treated as plain K×N row-major here
    float*            C,
    int M, int N, int K,
    int /*num_threads*/)
{
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float a_val = bf16_to_f32(A[m * K + k]);
            for (int n = 0; n < N; ++n) {
                C[m * N + n] += a_val * bf16_to_f32(B_packed[k * N + n]);
            }
        }
    }
}
