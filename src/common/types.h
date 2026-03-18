#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>  // memcpy

// ---------------------------------------------------------------------------
// BFloat16 type
// ---------------------------------------------------------------------------
// GCC >= 12 on AArch64 exposes __bf16 as a native hardware type.
// On other compilers/platforms we fall back to a uint16_t shell that supports
// conversation to/from float through bit manipulation.

#if defined(__aarch64__) && defined(__ARM_BF16_FORMAT_ALTERNATIVE) && \
    (defined(__GNUC__) && __GNUC__ >= 12)
    // Native __bf16 available — use it directly for intrinsics
    using bfloat16_t = __bf16;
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
#if MINI_DECODE_NATIVE_BF16
    return (bfloat16_t)f;
#else
    // Round-to-nearest-even: add round bit, then truncate.
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    // Handle NaN
    if ((bits & 0x7FFFFFFF) > 0x7F800000) {
        return bfloat16_t(static_cast<uint16_t>((bits >> 16) | 0x0040)); // quiet NaN
    }
    uint32_t rounding = 0x00008000 + ((bits >> 16) & 1);
    bits += rounding;
    return bfloat16_t(static_cast<uint16_t>(bits >> 16));
#endif
}

/// Convert bfloat16 to float32.
inline float bf16_to_f32(bfloat16_t bf) {
#if MINI_DECODE_NATIVE_BF16
    return (float)bf;
#else
    uint32_t bits = static_cast<uint32_t>(bf.bits) << 16;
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
