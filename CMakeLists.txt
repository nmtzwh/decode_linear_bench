cmake_minimum_required(VERSION 3.20)
project(mini_decode LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Platform detection & compiler flags
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(IS_AARCH64 TRUE)
else()
    set(IS_AARCH64 FALSE)
endif()

if(IS_AARCH64)
    # SVE2 + VLA (scalable): works with GCC >= 12.3 and Clang >= 14
    add_compile_options(
        -march=armv9-a+sve2
        -O3
        -funroll-loops
        -ffast-math
    )
    message(STATUS "AArch64 detected — enabling SVE2 + VLA compilation flags")
else()
    # x86 host (for cross-compile builds the toolchain file overrides this)
    add_compile_options(-O2)
    message(STATUS "Non-AArch64 host — no SVE2 flags")
endif()

# ---------------------------------------------------------------------------
# OpenMP
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)

# ---------------------------------------------------------------------------
# OpenBLAS  (used by correctness_test only)
# ---------------------------------------------------------------------------
find_package(BLAS REQUIRED)
# Also find the CBLAS header — prefer system header, fallback path
find_path(CBLAS_INCLUDE_DIR cblas.h
    HINTS /usr/include/openblas /usr/include /usr/local/include
)
if(NOT CBLAS_INCLUDE_DIR)
    message(WARNING "cblas.h not found — set CBLAS_INCLUDE_DIR manually if needed")
endif()

# ---------------------------------------------------------------------------
# Google Benchmark (FetchContent)
# ---------------------------------------------------------------------------
include(FetchContent)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.4
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(googlebenchmark)

# ---------------------------------------------------------------------------
# Source files
# ---------------------------------------------------------------------------
set(COMMON_SOURCES
    # header-only — no .cpp needed for common/
)

set(KERNEL_SOURCES
    src/kernel/gemv_naive.cpp
    src/kernel/gemv_sve.cpp
)

set(PACK_SOURCES
    src/pack/pack_sve.cpp
)

# ---------------------------------------------------------------------------
# Target: correctness_test
# ---------------------------------------------------------------------------
add_executable(correctness_test
    src/bench/correctness_test.cpp
    ${KERNEL_SOURCES}
    ${PACK_SOURCES}
)
target_include_directories(correctness_test PRIVATE
    src
    ${CBLAS_INCLUDE_DIR}
)
target_link_libraries(correctness_test PRIVATE
    OpenMP::OpenMP_CXX
    ${BLAS_LIBRARIES}
)

# ---------------------------------------------------------------------------
# Target: bandwidth_bench
# ---------------------------------------------------------------------------
add_executable(bandwidth_bench
    src/bench/bandwidth_bench.cpp
    ${KERNEL_SOURCES}
    ${PACK_SOURCES}
)
target_include_directories(bandwidth_bench PRIVATE
    src
)
target_link_libraries(bandwidth_bench PRIVATE
    OpenMP::OpenMP_CXX
    benchmark::benchmark
    benchmark::benchmark_main
)

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS bandwidth_bench correctness_test RUNTIME DESTINATION bin)
