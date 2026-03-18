#pragma once

#include <chrono>
#include <cstddef>
#include <string>

/// High-resolution wall-clock timer.
///
/// Usage:
///   Timer t;
///   t.start();
///   // ... work ...
///   t.stop();
///   double ns  = t.elapsed_ns();
///   double bw  = t.bandwidth_gbps(bytes);
class Timer {
public:
    using Clock    = std::chrono::high_resolution_clock;
    using TimePoint = Clock::time_point;

    void start() { t_start_ = Clock::now(); }
    void stop()  { t_end_   = Clock::now(); }

    /// Elapsed time in nanoseconds between last start() and stop() calls.
    double elapsed_ns() const {
        return static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_end_ - t_start_).count());
    }

    /// Elapsed time in milliseconds.
    double elapsed_ms() const { return elapsed_ns() * 1e-6; }

    /// Elapsed time in seconds.
    double elapsed_s() const { return elapsed_ns() * 1e-9; }

    /// Memory bandwidth in GB/s given the number of bytes transferred.
    /// Uses the SI definition (1 GB = 1e9 bytes).
    double bandwidth_gbps(std::size_t bytes) const {
        double seconds = elapsed_s();
        if (seconds <= 0.0) return 0.0;
        return static_cast<double>(bytes) / seconds / 1e9;
    }

private:
    TimePoint t_start_{};
    TimePoint t_end_{};
};
