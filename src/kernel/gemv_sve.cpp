#include "kernel/gemv_kernel.h"
#include "common/types.h"

#include <cstring>
#include <cstddef>
#include <algorithm>

// ---------------------------------------------------------------------------
// SVE2 VLA GEMV kernel  —  BF16 weight matrix, FP32 output
// ---------------------------------------------------------------------------
//
// Tile layout (set by prepack_b, NR = 2 × svcnth()):
//   B_packed[tile t, row k, col j] = B_src[k, t*NR + j],  j ∈ [0, NR)
//
// Each N-tile is processed by one OpenMP thread.  For every (m, tile) pair
// the kernel accumulates into FOUR FP32 SVE registers:
//
//   acc0 : FP32 lanes covering tile columns  [0,           VL_f)
//   acc1 : FP32 lanes covering tile columns  [VL_f,        VL_h)
//   acc2 : FP32 lanes covering tile columns  [VL_h,        VL_h + VL_f)
//   acc3 : FP32 lanes covering tile columns  [VL_h + VL_f, NR  )
//
// where VL_h   = svcnth()  (BF16 lanes per SVE register)
//       VL_f   = svcntw()  (FP32 lanes) = VL_h / 2
//       NR     = 2 * VL_h  = 4 * VL_f
//
// ---------------------------------------------------------------------------
// Why svbfdot and how we use it
// ---------------------------------------------------------------------------
//
//   svbfdot_f32(acc, va, vb):
//     acc[i] += va[2i]*vb[2i] + va[2i+1]*vb[2i+1]   (each FP32 lane i)
//
// We want: acc[n] += A[m,k]*B[k,n] + A[m,k+1]*B[k+1,n]  for each tile col n.
//
// Build the interleaved A vector:
//   va_paired = svzip1(dup(A[k]), dup(A[k+1]))
//             = [A[k], A[k+1], A[k], A[k+1], ...]   (VL_h BF16)
//
// Build the interleaved B vector (lower VL_h columns of the tile):
//   vb_lo_k  = B_packed[k,   0..VL_h-1]         (VL_h BF16, one SVE register)
//   vb_lo_k1 = B_packed[k+1, 0..VL_h-1]         (VL_h BF16)
//   vb0 = svzip1(vb_lo_k, vb_lo_k1)
//       = [B[k,0], B[k+1,0], B[k,1], B[k+1,1], ...] (first  VL_f pairs → VL_h elems)
//   vb1 = svzip2(vb_lo_k, vb_lo_k1)            (second VL_f pairs)
//
//   acc0 = svbfdot(acc0, va_paired, vb0)
//        → acc0[i] = A[k]*B[k,i] + A[k+1]*B[k+1,i]  for i in [0, VL_f)   ✓
//   acc1 = svbfdot(acc1, va_paired, vb1)
//        → acc1[i] = A[k]*B[k, VL_f+i] + ...                               ✓
//
// Repeat for the upper VL_h columns → acc2, acc3.
// ---------------------------------------------------------------------------

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BF16)
#  include <arm_sve.h>
#  define HAVE_SVE 1
#else
#  define HAVE_SVE 0
#endif

#include "pack/pack.h"   // default_nr()

#if defined(_OPENMP)
#  include <omp.h>
#endif

// ---------------------------------------------------------------------------
// Scalar fallback  (x86 host, QEMU without BF16 support, etc.)
// ---------------------------------------------------------------------------
static void gemv_scalar_fallback(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int M, int N, int K,
    int num_threads,
    int nr)
{
    const int num_tiles = (N + nr - 1) / nr;

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < num_tiles; ++t) {
        const int n_start = t * nr;
        const int n_len   = std::min(nr, N - n_start);

        const bfloat16_t* b_tile =
            B_packed + static_cast<std::size_t>(t) * K * nr;

        // Per-tile local accumulator — avoids false sharing on C
        alignas(64) float acc[256] = {};

        for (int m = 0; m < M; ++m) {
            std::fill(acc, acc + n_len, 0.0f);

            const bfloat16_t* a_row = A + m * K;
            for (int k = 0; k < K; ++k) {
                float a_val = bf16_to_f32(a_row[k]);
                for (int nn = 0; nn < n_len; ++nn)
                    acc[nn] += a_val * bf16_to_f32(b_tile[k * nr + nn]);
            }

            float* c_row = C + m * N;
            for (int nn = 0; nn < n_len; ++nn)
                c_row[n_start + nn] += acc[nn];
        }
    }
}

// ---------------------------------------------------------------------------
// SVE2 path with svbfdot_f32
// ---------------------------------------------------------------------------
#if HAVE_SVE

static void gemv_sve_aarch64(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int M, int N, int K,
    int num_threads,
    int nr)
{
    const int vl_h      = static_cast<int>(svcnth()); // BF16 lanes per SVE register
    const int vl_f      = static_cast<int>(svcntw()); // FP32 lanes = vl_h / 2
    const int num_tiles = (N + nr - 1) / nr;

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < num_tiles; ++t) {
        const int n_start = t * nr;
        const int n_len   = std::min(nr, N - n_start);

        const __bf16* b_tile =
            reinterpret_cast<const __bf16*>(B_packed) +
            static_cast<std::ptrdiff_t>(t) * K * nr;

        // Temp buffer: NR FP32 values → written back to C after the tile.
        // Avoids false sharing and bounds-checks on every SVE store.
        // Max NR at SVE-512: 2*32 = 64 FP32 values.
        alignas(64) float tmp[256];

        // All-true predicates
        const svbool_t pg_h = svptrue_b16();
        const svbool_t pg_f = svptrue_b32();

        for (int m = 0; m < M; ++m) {
            const __bf16* a_row =
                reinterpret_cast<const __bf16*>(A) + m * K;

            // ------------------------------------------------------------------
            // Four FP32 accumulators, each VL_f = svcntw() lanes wide.
            // Together they cover NR = 2*VL_h = 4*VL_f output columns.
            // ------------------------------------------------------------------
            svfloat32_t acc0 = svdup_n_f32(0.0f);   // cols [0,      VL_f)
            svfloat32_t acc1 = svdup_n_f32(0.0f);   // cols [VL_f,   VL_h)
            svfloat32_t acc2 = svdup_n_f32(0.0f);   // cols [VL_h,   VL_h+VL_f)
            svfloat32_t acc3 = svdup_n_f32(0.0f);   // cols [VL_h+VL_f, NR)

            // ------------------------------------------------------------------
            // Main K loop — 2 elements per iteration via svbfdot_f32.
            // ------------------------------------------------------------------
            int k = 0;
            for (; k + 1 < K; k += 2) {
                // ---- A: build interleaved broadcast ----
                // va_paired = [A[k], A[k+1], A[k], A[k+1], ...]  (VL_h BF16)
                const svbfloat16_t va_k     = svdup_n_bf16(a_row[k]);
                const svbfloat16_t va_k1    = svdup_n_bf16(a_row[k + 1]);
                const svbfloat16_t va_paired = svzip1_bf16(va_k, va_k1);

                // ---- B: load two consecutive K-rows from the tile ----
                const __bf16* bp_k  = b_tile +  k      * nr;
                const __bf16* bp_k1 = b_tile + (k + 1) * nr;

                const svbfloat16_t vb_lo_k  = svld1_bf16(pg_h, bp_k);         // lower VL_h cols, row k
                const svbfloat16_t vb_lo_k1 = svld1_bf16(pg_h, bp_k1);        //                  row k+1
                const svbfloat16_t vb_hi_k  = svld1_bf16(pg_h, bp_k  + vl_h); // upper VL_h cols, row k
                const svbfloat16_t vb_hi_k1 = svld1_bf16(pg_h, bp_k1 + vl_h); //                  row k+1

                // ---- Interleave B rows for svbfdot ----
                // svzip1(b_k, b_k1)[2i] = b_k[i], [2i+1] = b_k1[i]
                //   → svbfdot lane i: acc[i] += A[k]*b_k[i] + A[k+1]*b_k1[i]
                const svbfloat16_t vb0 = svzip1_bf16(vb_lo_k, vb_lo_k1);  // → acc0
                const svbfloat16_t vb1 = svzip2_bf16(vb_lo_k, vb_lo_k1);  // → acc1
                const svbfloat16_t vb2 = svzip1_bf16(vb_hi_k, vb_hi_k1);  // → acc2
                const svbfloat16_t vb3 = svzip2_bf16(vb_hi_k, vb_hi_k1);  // → acc3

                acc0 = svbfdot_f32(acc0, va_paired, vb0);
                acc1 = svbfdot_f32(acc1, va_paired, vb1);
                acc2 = svbfdot_f32(acc2, va_paired, vb2);
                acc3 = svbfdot_f32(acc3, va_paired, vb3);
            }

            // ------------------------------------------------------------------
            // K-tail: odd K — handle the last element without a pair.
            // Set the phantom k+1 to zero: acc[i] += A[k]*B[k,i] + 0*0 = A[k]*B[k,i]
            // ------------------------------------------------------------------
            if (k < K) {
                const svbfloat16_t va_k    = svdup_n_bf16(a_row[k]);
                const svbfloat16_t va_zero = svdup_n_bf16(static_cast<__bf16>(0.0f));
                const svbfloat16_t va_paired = svzip1_bf16(va_k, va_zero);

                const __bf16* bp_k = b_tile + k * nr;
                const svbfloat16_t vb_lo_k = svld1_bf16(pg_h, bp_k);
                const svbfloat16_t vb_hi_k = svld1_bf16(pg_h, bp_k + vl_h);

                const svbfloat16_t vb0 = svzip1_bf16(vb_lo_k, va_zero);
                const svbfloat16_t vb1 = svzip2_bf16(vb_lo_k, va_zero);
                const svbfloat16_t vb2 = svzip1_bf16(vb_hi_k, va_zero);
                const svbfloat16_t vb3 = svzip2_bf16(vb_hi_k, va_zero);

                acc0 = svbfdot_f32(acc0, va_paired, vb0);
                acc1 = svbfdot_f32(acc1, va_paired, vb1);
                acc2 = svbfdot_f32(acc2, va_paired, vb2);
                acc3 = svbfdot_f32(acc3, va_paired, vb3);
            }

            // ------------------------------------------------------------------
            // Store accumulators into tmp[] then scatter-add to C.
            // Layout in tmp:
            //   [0 .. VL_f-1]         ← acc0
            //   [VL_f .. 2*VL_f-1]    ← acc1   (= [VL_f .. VL_h-1])
            //   [2*VL_f .. 3*VL_f-1]  ← acc2   (= [VL_h .. VL_h+VL_f-1])
            //   [3*VL_f .. 4*VL_f-1]  ← acc3   (= [VL_h+VL_f .. NR-1])
            // ------------------------------------------------------------------
            svst1_f32(pg_f, tmp,            acc0);
            svst1_f32(pg_f, tmp + vl_f,     acc1);
            svst1_f32(pg_f, tmp + 2 * vl_f, acc2);
            svst1_f32(pg_f, tmp + 3 * vl_f, acc3);

            float* c_row = C + m * N;
            for (int nn = 0; nn < n_len; ++nn)
                c_row[n_start + nn] += tmp[nn];
        }
    }
}
#endif // HAVE_SVE

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------
void gemv_sve(
    const bfloat16_t* A,
    const bfloat16_t* B_packed,
    float*            C,
    int M, int N, int K,
    int num_threads)
{
    const int nr = default_nr();
#if HAVE_SVE
    gemv_sve_aarch64(A, B_packed, C, M, N, K, num_threads, nr);
#else
    // On x86 / QEMU without __ARM_FEATURE_SVE_BF16: fall back to scalar so
    // the correctness_test binary compiles and runs on any host.
    gemv_scalar_fallback(A, B_packed, C, M, N, K, num_threads, nr);
#endif
}

// ---------------------------------------------------------------------------
// Kernel registry
// ---------------------------------------------------------------------------
GemvKernelFn get_kernel(KernelType type) {
    switch (type) {
        case KernelType::NAIVE: return gemv_naive;
        case KernelType::SVE:   return gemv_sve;
        default:                return nullptr;
    }
}
