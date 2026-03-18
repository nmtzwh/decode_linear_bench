#pragma once

#include "common/types.h"
#include <cstddef>

// ---------------------------------------------------------------------------
// B-matrix pre-packing interface
// ---------------------------------------------------------------------------
//
// The weight matrix B is stored in row-major layout: B[k][n] = B_src[k*N + n].
//
// For efficient GEMV streaming we reorder B into a tiled layout where the
// data accessed by a single micro-kernel invocation is contiguous in memory:
//
//   Tile size: NR columns × K rows  (NR = 2 × VL_elems, i.e., vector length
//              in BF16 elements × 2, so that two SVE registers cover the
//              full N-slice per K iteration).
//
//   Packed layout (conceptual):
//     For each N-tile t = 0..ceil(N/NR)-1:
//       For each k = 0..K-1:
//         B_packed[t*K*NR + k*NR + 0..NR-1] = B_src[k*N + t*NR + 0..NR-1]
//
//   The last tile may be padded with zeros to a full NR width.
//
// Parameters:
//   B_src    : input  [K × N] row-major BFloat16 matrix
//   B_packed : output buffer, must be at least packed_size(K, N, nr) elements
//   K, N     : dimensions
//   nr       : number of BF16 elements per N-tile (pass 0 to auto-select from VL)

/// Return the number of elements required for the packed buffer.
std::size_t packed_size(int K, int N, int nr);

/// Return the recommended NR (N-register tile width in BF16 elements) for
/// the current SVE vector length.  Falls back to 16 on non-SVE platforms.
int default_nr();

/// Pre-pack B from row-major [K×N] into the tiled layout described above.
/// nr == 0 → use default_nr().
void prepack_b(
    const bfloat16_t* B_src,
    bfloat16_t*       B_packed,
    int               K,
    int               N,
    int               nr = 0);
