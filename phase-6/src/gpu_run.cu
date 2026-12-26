#include "gpu_run.h"

#include "partition.h"

#include <cuda_runtime.h>
#include <stdlib.h>

static int gpu_failed(cudaError_t error, const char *action)
{
    if (error == cudaSuccess) return 0;
    print_error("GPU: %s failed: %s", action, cudaGetErrorString(error));
    return 1;
}

static int smaller(int a, int b) { return a < b ? a : b; }

/* Most source rows needed by any band of `band_rows` output rows. */
static int largest_source_band(const ScaleJob *job, int begin, int end, int band_rows)
{
    int y, first, last, most = 0;
    for (y = begin; y < end; y += band_rows) {
        needed_source_rows(job, y, smaller(y + band_rows, end), &first, &last);
        if (last - first > most) most = last - first;
    }
    return most;
}

int gpu_open(const ScaleJob *job, const Options *options, int begin, int end,
             GpuBuffers *gpu)
{
    int devices = 0, rows = end - begin;
    size_t available = 0, installed = 0;
    cudaError_t error;

    /* CUDA normally loads a kernel at its first launch, which would be counted
     * as compute time. Loading it at start-up counts it as setup. */
#ifdef _WIN32
    if (!getenv("CUDA_MODULE_LOADING")) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    error = cudaGetDeviceCount(&devices);

    gpu->src = gpu->dst = NULL;
    if (error != cudaSuccess || devices == 0) {
        print_error("no usable NVIDIA GPU: %s",
                    error == cudaSuccess ? "none found" : cudaGetErrorString(error));
        return EXIT_GPU;
    }
    /* Ranks on the same machine take turns choosing a GPU. */
    if (gpu_failed(cudaSetDevice(options->local_rank % devices), "selecting the device")
        || gpu_failed(cudaMemGetInfo(&available, &installed), "reading free memory"))
        return EXIT_GPU;

    if (options->gpu_rows > 0) rows = smaller(rows, options->gpu_rows);
    /* Halve the band until it fits. Another rank may take memory between the
     * check and the allocation, so a failed allocation also halves it. */
    for (; rows > 0; rows /= 2) {
        const size_t src_bytes = (size_t)largest_source_band(job, begin, end, rows)
                               * job->src_w * job->channels;
        const size_t dst_bytes = (size_t)rows * job->dst_w * job->channels;
        if (src_bytes + dst_bytes > available / 10 * 9) continue;
        if (cudaMalloc((void **)&gpu->src, src_bytes) == cudaSuccess
            && cudaMalloc((void **)&gpu->dst, dst_bytes) == cudaSuccess) {
            gpu->band_rows = rows;
            return EXIT_OK;
        }
        gpu_close(gpu);
    }
    print_error("GPU: not enough free memory for even one output row");
    return EXIT_MEMORY;
}

int gpu_scale_rows(const ScaleJob *job, const GpuBuffers *gpu, LaunchKernel launch,
                   const uint8_t *src, int src_first_row, int begin, int end,
                   uint8_t *dst, Timings *timings)
{
    const size_t src_stride = (size_t)job->src_w * job->channels;
    const size_t dst_stride = (size_t)job->dst_w * job->channels;
    int y;

    for (y = begin; y < end; y += gpu->band_rows) {
        const int rows = smaller(gpu->band_rows, end - y);
        int first, last;
        double t0, t1, t2;

        needed_source_rows(job, y, y + rows, &first, &last);
        t0 = now_seconds();
        if (gpu_failed(cudaMemcpy(gpu->src, src + (size_t)(first - src_first_row) * src_stride,
                                  (size_t)(last - first) * src_stride, cudaMemcpyHostToDevice),
                       "copying to the GPU"))
            return EXIT_GPU;
        t1 = now_seconds();
        launch(job, gpu->src, first, y, rows, gpu->dst);
        /* A launch returns at once, so errors and timings need both calls. */
        if (gpu_failed(cudaGetLastError(), "starting the kernel")
            || gpu_failed(cudaDeviceSynchronize(), "running the kernel"))
            return EXIT_GPU;
        t2 = now_seconds();
        if (gpu_failed(cudaMemcpy(dst + (size_t)(y - begin) * dst_stride, gpu->dst,
                                  (size_t)rows * dst_stride, cudaMemcpyDeviceToHost),
                       "copying from the GPU"))
            return EXIT_GPU;
        timings->compute += t2 - t1;
        timings->transfer += (t1 - t0) + (now_seconds() - t2);
    }
    return EXIT_OK;
}

void gpu_close(GpuBuffers *gpu)
{
    if (gpu->src) cudaFree(gpu->src);
    if (gpu->dst) cudaFree(gpu->dst);
    gpu->src = gpu->dst = NULL;
}

int gpu_compute(const ScaleJob *job, const Options *options, LaunchKernel launch,
                const uint8_t *src, int src_first_row, int begin, int end,
                uint8_t *dst, Timings *timings)
{
    const double start = now_seconds();
    GpuBuffers gpu;
    int status = gpu_open(job, options, begin, end, &gpu);

    timings->setup += now_seconds() - start;
    if (status != EXIT_OK) return status;
    status = gpu_scale_rows(job, &gpu, launch, src, src_first_row, begin, end, dst, timings);
    gpu_close(&gpu);
    return status;
}
