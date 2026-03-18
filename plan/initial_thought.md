# LLM decode linear bandwidth analysis

## 1. What is the target?

- Make full use of the bandwidth of the CPU memory
- Linear operation in LLM decode stage with typical shapes, i.e. M = 1~16, N/K = 1024-8192
- Use SVE2 instruction set with Vector Length Agnostic (VLA) programming model
- Use 16-bit floating point format (BFloat16)
- Multithread platform (32-128 threads) within 1 NUMA node 

## 2. How to measure the bandwidth?

- Use timer to measure exectution time
- Calculate the bandwidth based on B matrix size and execution time
- Compare with the theoretical bandwidth
- Please make sure B matrix is stored in the main memory, not in the cache (clean cache after each measurement)

## 3. How to optimize the bandwidth?

- Use loop tiling to improve the cache locality
- Use loop unrolling to improve the instruction-level parallelism
- Use vectorization to improve the data-level parallelism
- Use prefetching to hide the memory latency
- Prepack B matrix to improve the cache locality, this can be done outside of the benchmark loop
- Optimize memory allocation and prevent false sharing and true sharing among threads
- Use OpenMP to parallelize the computation

## 4. implmentation details

- Use C++ language to implement the code
- Use GCC compiler to compile the code (GCC version higher that 12.3.0)
- Use OpenMP to parallelize the computation
- Use SVE2 instruction set with Vector Length Agnostic (VLA) programming model
- Use 16-bit floating point format (BFloat16)
- Use c++ high accuracy timer to measure exectution time
- Calculate the bandwidth based on B matrix size and execution time
- Compare with the theoretical bandwidth
- Please make sure B matrix is stored in the main memory, not in the cache (clean cache after each measurement)
- Use google benchmark to measure the performance
- Use Qemu to simulate aarch64 CPU and check the correctness of the code on x86 CPU