#pragma once

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// Cache flush utilities
// ---------------------------------------------------------------------------
// Goal: evict a buffer from all CPU cache levels so that subsequent accesses
// measure true DRAM bandwidth rather than cache hit latency.
//
// On AArch64:  uses DC CIVAC (Clean and Invalidate by VA to PoC).
// On x86:      uses CLFLUSHOPT if available, otherwise CLFLUSH.
// Cache line size is assumed to be 64 bytes (safe for all modern CPUs).

static constexpr std::size_t CACHE_LINE_SIZE = 64;

/// Issue a full memory fence / store barrier.
inline void memory_barrier() {
#if defined(__aarch64__)
    __asm__ volatile("dmb ish" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("mfence" ::: "memory");
#else
    __sync_synchronize();
#endif
}

/// Flush every cache line of [ptr, ptr+bytes) from all levels of the CPU
/// cache hierarchy so that the next read will come from main memory.
inline void flush_cache(const void* ptr, std::size_t bytes) {
    const char* p   = static_cast<const char*>(ptr);
    const char* end = p + bytes;

    // Align down to cache-line boundary
    p = reinterpret_cast<const char*>(
            reinterpret_cast<uintptr_t>(p) & ~(CACHE_LINE_SIZE - 1));

    while (p < end) {
#if defined(__aarch64__)
        // DC CIVAC: Clean and Invalidate to Point of Coherency
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
#elif defined(__x86_64__) || defined(__i386__)
    #if defined(__clang__) || (defined(__GNUC__) && \
        (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 9)))
        __builtin_ia32_clflushopt(p);
    #else
        __asm__ volatile("clflush (%0)" :: "r"(p) : "memory");
    #endif
#else
        // Best-effort: at least a compiler barrier
        __asm__ volatile("" ::: "memory");
#endif
        p += CACHE_LINE_SIZE;
    }

    // Ensure all flush instructions have completed before we return
    memory_barrier();
}

/// Flush a typed array of N elements from the cache.
template <typename T>
inline void flush_array(const T* data, std::size_t count) {
    flush_cache(data, count * sizeof(T));
}
