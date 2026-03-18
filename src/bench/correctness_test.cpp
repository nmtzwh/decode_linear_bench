// ---------------------------------------------------------------------------
// Correctness test: SVE kernel vs OpenBLAS golden reference
// ---------------------------------------------------------------------------
//
// Usage:
//   ./correctness_test [--verbose]
//
// Under QEMU set a small size via environment variable:
//   MINI_DECODE_SIZES=small ./correctness_test
//
// Build requirement: link with OpenBLAS (-lopenblas) and -DHAVE_OPENBLAS.

#include "kernel/gemv_kernel.h"
#include "pack/pack.h"
#include "common/types.h"

#include <cblas.h>

#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>
#include <string>

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

/// Allocate a BF16 matrix filled with random values in [-1, 1].
static std::vector<bfloat16_t> random_bf16(int rows, int cols, unsigned seed = 42) {
    std::srand(seed);
    std::vector<bfloat16_t> v(rows * cols);
    for (auto& x : v) {
        float f = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
        x = f32_to_bf16(f);
    }
    return v;
}

/// Run OpenBLAS sgemm with BF16 inputs upcast to FP32.
/// Returns C = A_f32 * B_f32  (FP32 result)
static std::vector<float> openblas_reference(
    const bfloat16_t* A, int M, int K,
    const bfloat16_t* B, int N)
{
    // Upcast inputs to FP32
    std::vector<float> A_f32(M * K), B_f32(K * N);
    for (int i = 0; i < M * K; ++i) A_f32[i] = bf16_to_f32(A[i]);
    for (int i = 0; i < K * N; ++i) B_f32[i] = bf16_to_f32(B[i]);

    std::vector<float> C_ref(M * N, 0.0f);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K,
                1.0f,
                A_f32.data(), K,
                B_f32.data(), N,
                0.0f,
                C_ref.data(), N);
    return C_ref;
}

/// Compare two FP32 matrices element-wise.
/// Returns the max relative error and prints details if verbose.
static float max_rel_error(
    const float* got, const float* ref, int M, int N,
    bool verbose, const char* label)
{
    float max_err = 0.0f;
    int   fail_n  = 0;
    for (int i = 0; i < M * N; ++i) {
        float denom = std::fabs(ref[i]) + 1e-6f;
        float err   = std::fabs(got[i] - ref[i]) / denom;
        if (err > max_err) max_err = err;
        if (err > 1e-2f) {
            ++fail_n;
            if (verbose && fail_n <= 10)
                printf("  [%s] idx=%d  got=%g  ref=%g  rel_err=%g\n",
                       label, i, got[i], ref[i], err);
        }
    }
    return max_err;
}

// ---------------------------------------------------------------------------
// Test case
// ---------------------------------------------------------------------------
struct TestCase { int M, N, K; };

static bool run_test(const TestCase& tc, bool verbose) {
    int M = tc.M, N = tc.N, K = tc.K;
    printf("  Test M=%-3d N=%-5d K=%-5d  ... ", M, N, K);

    // Generate random BF16 matrices (row-major)
    auto A = random_bf16(M, K, 1);
    auto B = random_bf16(K, N, 2);

    // Reference: OpenBLAS
    auto C_ref = openblas_reference(A.data(), M, K, B.data(), N);

    // Pack B
    int nr = default_nr();
    std::vector<bfloat16_t> B_packed(packed_size(K, N, nr));
    prepack_b(B.data(), B_packed.data(), K, N, nr);

    // ---- Test 1: Naive kernel ----
    {
        std::vector<float> C_naive(M * N, 0.0f);
        gemv_naive(A.data(), B.data(), C_naive.data(), M, N, K, 1);
        float err = max_rel_error(C_naive.data(), C_ref.data(), M, N, verbose, "naive");
        if (err > 1e-2f) {
            printf("FAIL (naive, max_rel_err=%g)\n", err);
            return false;
        }
    }

    // ---- Test 2: SVE kernel ----
    {
        std::vector<float> C_sve(M * N, 0.0f);
        gemv_sve(A.data(), B_packed.data(), C_sve.data(), M, N, K, 1);
        float err = max_rel_error(C_sve.data(), C_ref.data(), M, N, verbose, "sve");
        if (err > 1e-2f) {
            printf("FAIL (sve, max_rel_err=%g)\n", err);
            return false;
        }
        printf("PASS (max_rel_err=%g)\n", err);
    }

    return true;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    bool verbose = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--verbose") verbose = true;

    const char* sizes_env = std::getenv("MINI_DECODE_SIZES");
    bool small_only = (sizes_env && std::string(sizes_env) == "small");

    // Full test matrix (small subset for QEMU)
    std::vector<TestCase> cases;
    if (small_only) {
        cases = {
            {1,  64,  64},
            {4,  128, 128},
            {1,  256, 256},
        };
        printf("[correctness_test] Running SMALL test set (QEMU mode)\n");
    } else {
        cases = {
            {1,  1024, 1024},
            {4,  1024, 1024},
            {8,  2048, 2048},
            {16, 4096, 4096},
            {1,  8192, 4096},
            {4,  4096, 8192},
            // Edge cases
            {1,  1,    1},
            {1,  33,   64},   // non-tile-aligned N
            {3,  100,  200},  // non-tile-aligned M and N
        };
        printf("[correctness_test] Running FULL test set\n");
    }

    int passed = 0, total = static_cast<int>(cases.size());
    for (const auto& tc : cases)
        if (run_test(tc, verbose)) ++passed;

    printf("\n[correctness_test] %d / %d tests passed.\n", passed, total);
    return (passed == total) ? 0 : 1;
}
