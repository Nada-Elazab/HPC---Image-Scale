/* A tiny stand-in for CUDA that runs kernels on CPU threads. It exists to test
 * kernel logic (indexing, __syncthreads, shared memory, bands, device choice)
 * on machines without a GPU. It says nothing about speed, and it does not
 * replace testing on real hardware. See build.py. */
#ifndef EMULATED_CUDA_RUNTIME_H
#define EMULATED_CUDA_RUNTIME_H

#include <barrier>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define __global__ static
#define __shared__ static /* blocks run one after another, so static is enough */

struct EmulatedIndex { int x; };
inline thread_local EmulatedIndex threadIdx, blockIdx;
inline thread_local std::barrier<> *emulated_barrier;
inline void __syncthreads() { emulated_barrier->arrive_and_wait(); }

template <class Kernel>
void emulate(int blocks, int threads, Kernel kernel)
{
    std::barrier<> barrier(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] {
            emulated_barrier = &barrier;
            threadIdx.x = t;
            for (int b = 0; b < blocks; b++) {
                blockIdx.x = b;
                kernel();
                barrier.arrive_and_wait();
            }
        });
    for (auto &thread : pool) thread.join();
}

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorInvalidDevice = 101 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

inline int emulated_setting(const char *name, int fallback)
{
    const char *text = std::getenv(name);
    return text ? std::atoi(text) : fallback;
}
inline const char *cudaGetErrorString(cudaError_t) { return "emulated error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int *n)
{
    *n = emulated_setting("EMULATED_GPUS", 2);
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int d)
{
    return d < emulated_setting("EMULATED_GPUS", 2) ? cudaSuccess : cudaErrorInvalidDevice;
}
inline size_t emulated_memory() { return (size_t)emulated_setting("EMULATED_GPU_BYTES", 1 << 30); }
inline cudaError_t cudaMemGetInfo(size_t *available, size_t *installed)
{
    *available = *installed = emulated_memory();
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void **p, size_t n)
{
    *p = n <= emulated_memory() ? std::malloc(n) : nullptr;
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void *to, const void *from, size_t n, cudaMemcpyKind)
{
    std::memcpy(to, from, n);
    return cudaSuccess;
}
#endif
