// ---------------------------------------------------------------------------
// Bandwidth benchmark using Google Benchmark
// ---------------------------------------------------------------------------
//
// Measures the effective memory bandwidth achieved by the SVE GEMV kernel
// for decode-stage shapes: M ∈ {1,2,4,8,16}, N/K ∈ {1024,2048,4096,8192}.
//
// Bandwidth is computed as:  BW = sizeof(B_packed) / wall_time
// (B dominates because each element is read once; A and C are tiny by
// comparison and are typically in L1/L2.)
//
// Usage:
//   numactl --cpunodebind=0 --membind=0 \
//     ./bandwidth_bench --benchmark_format=console
//
//   Pass --peak_bw_gbps=<float> to print efficiency vs theoretical peak:
//   (Since Google Benchmark doesn't natively support custom args, use an
//    environment variable: MINI_DECODE_PEAK_BW=76.8)

#include <benchmark/benchmark.h>

#include "kernel/gemv_kernel.h"
#include "pack/pack.h"
#include "common/types.h"
#include "common/cache_utils.h"

#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdio>

// ---------------------------------------------------------------------------
// Benchmark fixture data (allocated once per fixture)
// ---------------------------------------------------------------------------
struct BenchData {
    std::vector<bfloat16_t> A;
    std::vector<bfloat16_t> B_packed;
    std::vector<float>       C;
    int M, N, K, nr;
    std::size_t b_bytes;
};

static BenchData make_data(int M, int N, int K) {
    BenchData d;
    d.M = M; d.N = N; d.K = K;
    d.nr = default_nr();

    d.A.resize(M * K);
    d.C.resize(M * N);

    // Fill A with arbitrary BF16 values
    for (int i = 0; i < M * K; ++i)
        d.A[i] = f32_to_bf16(static_cast<float>(i % 17) / 17.0f - 0.5f);

    // Generate unpacked B and pack it
    std::vector<bfloat16_t> B_raw(K * N);
    for (int i = 0; i < K * N; ++i)
        B_raw[i] = f32_to_bf16(static_cast<float>(i % 31) / 31.0f - 0.5f);

    std::size_t psz = packed_size(K, N, d.nr);
    d.B_packed.resize(psz);
    prepack_b(B_raw.data(), d.B_packed.data(), K, N, d.nr);

    d.b_bytes = psz * sizeof(bfloat16_t);
    return d;
}

// ---------------------------------------------------------------------------
// Benchmark function template
// ---------------------------------------------------------------------------
static void BM_GEMV(benchmark::State& state) {
    int M = static_cast<int>(state.range(0));
    int N = static_cast<int>(state.range(1));
    int K = static_cast<int>(state.range(2));
    int num_threads = static_cast<int>(state.range(3));

    BenchData d = make_data(M, N, K);

    auto* kernel = get_kernel(KernelType::SVE);

    // Effective bytes read per iteration: the packed B matrix
    // (A and C are negligible for decode shapes — they fit in L1)
    const std::size_t b_bytes = d.b_bytes;

    for (auto _ : state) {
        // Force B out of all caches so we measure DRAM bandwidth
        flush_array(d.B_packed.data(), d.B_packed.size());

        // Zero C each iteration (M×N FP32 is tiny, stays in L1)
        std::memset(d.C.data(), 0, d.C.size() * sizeof(float));

        auto t0 = std::chrono::high_resolution_clock::now();
        kernel(d.A.data(), d.B_packed.data(), d.C.data(), M, N, K, num_threads);
        auto t1 = std::chrono::high_resolution_clock::now();

        double ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        state.SetIterationTime(ns * 1e-9);
    }

    // Report bytes transferred and compute GB/s
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(b_bytes));

    // Custom counter: GB/s
    double avg_ns = state.GetAggregateReport().real_accumulated.cpu_time /
                    static_cast<double>(state.iterations()) * 1e9;
    // GetAggregateReport may not be available; use BytesProcessed instead.
    // Google Benchmark prints bytes/s automatically — that's our bandwidth.

    // Optionally compare against theoretical peak
    const char* peak_env = std::getenv("MINI_DECODE_PEAK_BW");
    if (peak_env) {
        double peak_gbps = std::atof(peak_env);
        double bw_gbps   = static_cast<double>(b_bytes) / (state.GetAggregateReport().real_accumulated.cpu_time / state.iterations()) / 1e9;
        state.counters["efficiency_%"] = benchmark::Counter(
            bw_gbps / peak_gbps * 100.0);
        (void)avg_ns;
    }
}

// ---------------------------------------------------------------------------
// Register benchmarks
// ---------------------------------------------------------------------------
// Args: M, N, K, num_threads
static void RegisterBenchmarks() {
    const int thread_count = [] {
        const char* e = std::getenv("OMP_NUM_THREADS");
        return e ? std::atoi(e) : 1;
    }();

    for (int M : {1, 2, 4, 8, 16}) {
        for (int NK : {1024, 2048, 4096, 8192}) {
            benchmark::RegisterBenchmark(
                ("GEMV/M=" + std::to_string(M) +
                 "/N=" + std::to_string(NK) +
                 "/K=" + std::to_string(NK)).c_str(),
                BM_GEMV)
            ->Args({M, NK, NK, thread_count})
            ->UseManualTime()
            ->Unit(benchmark::kMicrosecond);
        }
    }
}

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    RegisterBenchmarks();
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
