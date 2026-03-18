#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>  // memcpy
#include <cstdlib>  // posix_memalign, free

// ---------------------------------------------------------------------------
// BFloat16 type
// ---------------------------------------------------------------------------
// On AArch64 we include the system header to provide bfloat16_t (__bf16).
// On other compilers/platforms we fall back to a uint16_t shell that supports
// conversion to/from float through bit manipulation.

#if defined(__aarch64__)
    #include <arm_bf16.h>
    #define MINI_DECODE_NATIVE_BF16 1
#else
    // Fallback: opaque uint16_t wrapper
    struct bfloat16_t {
        uint16_t bits;
        bfloat16_t() = default;
        explicit bfloat16_t(uint16_t b) : bits(b) {}
    };
    #define MINI_DECODE_NATIVE_BF16 0
#endif

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------

/// Convert a float32 to bfloat16 (truncate lower 16 bits with rounding).
inline bfloat16_t f32_to_bf16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_SCALAR_ARITHMETIC)
    return vcvth_bf16_f32(f);
#else
    // Round-to-nearest-even: add round bit, then truncate.
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint16_t res;
    // Handle NaN
    if ((bits & 0x7FFFFFFF) > 0x7F800000) {
        res = static_cast<uint16_t>((bits >> 16) | 0x0040); // quiet NaN
    } else {
        uint32_t rounding = 0x00008000 + ((bits >> 16) & 1);
        bits += rounding;
        res = static_cast<uint16_t>(bits >> 16);
    }

#if MINI_DECODE_NATIVE_BF16
    bfloat16_t out;
    std::memcpy(&out, &res, 2);
    return out;
#else
    return bfloat16_t(res);
#endif
#endif
}

/// Convert bfloat16 to float32.
inline float bf16_to_f32(bfloat16_t bf) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_SCALAR_ARITHMETIC)
    return vcvtah_f32_bf16(bf);
#else
    uint16_t res;
#if MINI_DECODE_NATIVE_BF16
    std::memcpy(&res, &bf, 2);
#else
    res = bf.bits;
#endif

    uint32_t bits = static_cast<uint32_t>(res) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

// ---------------------------------------------------------------------------
// Matrix descriptor
// ---------------------------------------------------------------------------

/// Lightweight description of a 2-D matrix stored in row-major order.
struct MatrixDesc {
    void*   data;   ///< Pointer to element [0,0]
    int     rows;   ///< Number of rows
    int     cols;   ///< Number of columns
    int     stride; ///< Row stride in elements (>= cols)
};

// ---------------------------------------------------------------------------
// Alignment helper
// ---------------------------------------------------------------------------
/// Allocate size bytes aligned to align bytes.  Caller must free with
/// aligned_free().
inline void* aligned_alloc_helper(std::size_t size, std::size_t align = 64) {
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(size, align);
#else
    if (posix_memalign(&ptr, align, size) != 0) ptr = nullptr;
#endif
    return ptr;
}

inline void aligned_free_helper(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}
