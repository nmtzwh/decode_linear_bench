#include "pack/pack.h"
#include "common/types.h"

#include <cstring>   // memset, memcpy
#include <cstddef>

// ---------------------------------------------------------------------------
// SVE2 VLA pre-pack implementation
// ---------------------------------------------------------------------------
// On non-AArch64 platforms we compile the scalar fallback so that the code
// can be built and tested on x86 (with QEMU or native).

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#define HAVE_SVE 1
#else
#define HAVE_SVE 0
#endif

// ---------------------------------------------------------------------------
// default_nr: choose NR based on the runtime SVE vector length
// ---------------------------------------------------------------------------
int default_nr() {
#if HAVE_SVE
    // svcntb() returns the vector length in bytes at runtime.
    // Each BF16 element is 2 bytes, so VL_elems = svcntb() / 2.
    // We use 2×VL_elems as NR so that a pair of SVE Z-registers covers
    // one full N-tile in the inner loop.
    int vl_elems = static_cast<int>(svcnth()); // count of 16-bit lanes
    return 2 * vl_elems;
#else
    // Scalar fallback: pick a reasonable fixed tile width (16 BF16 = 32 bytes)
    return 16;
#endif
}

// ---------------------------------------------------------------------------
// packed_size
// ---------------------------------------------------------------------------
std::size_t packed_size(int K, int N, int nr) {
    if (nr <= 0) nr = default_nr();
    int num_tiles = (N + nr - 1) / nr;
    return static_cast<std::size_t>(num_tiles) * K * nr;
}

// ---------------------------------------------------------------------------
// prepack_b  — scalar implementation (correct on all platforms)
// ---------------------------------------------------------------------------
static void prepack_b_scalar(
    const bfloat16_t* B_src,
    bfloat16_t*       B_packed,
    int K, int N, int nr)
{
    int num_tiles = (N + nr - 1) / nr;
    // Zero-pad the whole output so padding lanes are safe to load
    std::memset(B_packed, 0, packed_size(K, N, nr) * sizeof(bfloat16_t));

    for (int t = 0; t < num_tiles; ++t) {
        int n_start = t * nr;
        bfloat16_t* dst_tile = B_packed + static_cast<std::size_t>(t) * K * nr;

        for (int k = 0; k < K; ++k) {
            const bfloat16_t* src_row = B_src + static_cast<std::size_t>(k) * N;
            bfloat16_t*       dst_row = dst_tile + k * nr;

            int n_len = (n_start + nr <= N) ? nr : (N - n_start);
            std::memcpy(dst_row, src_row + n_start, n_len * sizeof(bfloat16_t));
            // Remaining lanes already zeroed by memset above
        }
    }
}

#if HAVE_SVE
// ---------------------------------------------------------------------------
// prepack_b  — SVE2 VLA implementation
// ---------------------------------------------------------------------------
// We copy NR = 2 × VL_h16 BF16 elements per K row per tile.
// When NR > remaining N columns we rely on SVE predication so no out-of-
// bounds loads occur.
static void prepack_b_sve(
    const bfloat16_t* B_src,
    bfloat16_t*       B_packed,
    int K, int N, int nr)
{
    // nr is guaranteed to be 2 * svcnth() by the caller path.
    int vl = static_cast<int>(svcnth()); // BF16 lanes per register

    int num_tiles = (N + nr - 1) / nr;
    std::memset(B_packed, 0, packed_size(K, N, nr) * sizeof(bfloat16_t));

    for (int t = 0; t < num_tiles; ++t) {
        int n_start  = t * nr;
        int rem      = N - n_start;          // remaining cols in this tile

        // Predicates for the two halves of the NR-wide tile
        //   pg0: covers n_start + [0..vl)
        //   pg1: covers n_start + [vl..2*vl)
        svbool_t pg0 = (rem >= vl)
            ? svptrue_b16()
            : svwhilelt_b16(0, rem);
        svbool_t pg1 = (rem >= 2 * vl)
            ? svptrue_b16()
            : svwhilelt_b16(vl, rem);

        bfloat16_t* dst_tile = B_packed + static_cast<std::size_t>(t) * K * nr;

        for (int k = 0; k < K; ++k) {
            const __bf16* src_row =
                reinterpret_cast<const __bf16*>(B_src) +
                static_cast<std::ptrdiff_t>(k) * N + n_start;

            __bf16* dst_row =
                reinterpret_cast<__bf16*>(dst_tile) + k * nr;

            // Load up to VL elements from the first half of the tile
            svbfloat16_t v0 = svld1_bf16(pg0, src_row);
            svst1_bf16(pg0, dst_row, v0);

            // Load up to VL elements from the second half of the tile
            svbfloat16_t v1 = svld1_bf16(pg1, src_row + vl);
            svst1_bf16(pg1, dst_row + vl, v1);
        }
    }
}
#endif // HAVE_SVE

// ---------------------------------------------------------------------------
// prepack_b  — public entry point
// ---------------------------------------------------------------------------
void prepack_b(
    const bfloat16_t* B_src,
    bfloat16_t*       B_packed,
    int K, int N, int nr)
{
    if (nr <= 0) nr = default_nr();

#if HAVE_SVE
    // Use SVE path only when NR matches the expected 2×VL alignment
    if (nr == 2 * static_cast<int>(svcnth())) {
        prepack_b_sve(B_src, B_packed, K, N, nr);
        return;
    }
#endif
    prepack_b_scalar(B_src, B_packed, K, N, nr);
}
