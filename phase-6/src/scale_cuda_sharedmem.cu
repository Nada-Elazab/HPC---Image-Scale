/* Version 5: CUDA with on-chip shared memory.
 *
 * With a large factor there are few output pixels and each covers many source
 * rows. Here `slices` threads split those rows, write partial sums to
 * __shared__ memory, and combine them pairwise. A block of 256 threads
 * therefore handles 256 / slices output pixels.
 */
#include "gpu_run.h"

#include <cuda_runtime.h>

#define BLOCK_THREADS 256

__global__ void shared_kernel(ScaleJob job, const uint8_t *src, int src_first_row,
                              int begin, int rows, uint8_t *dst, int slices)
{
    __shared__ PixelSum partial[BLOCK_THREADS];
    const int me = threadIdx.x;
    const int slice = me % slices;
    const int64_t pixel = (int64_t)blockIdx.x * (BLOCK_THREADS / slices) + me / slices;
    /* Threads past the last pixel must still reach every __syncthreads(). */
    const bool active = pixel < (int64_t)rows * job.dst_w;
    const int x = active ? (int)(pixel % job.dst_w) : 0;
    const int y = active ? begin + (int)(pixel / job.dst_w) : 0;

    partial[me] = empty_sum();
    if (active) {
        int first, last;
        source_span(y, job.src_h, job.dst_h, &first, &last);
        const int64_t count = last - first;
        partial[me] = sum_rows(&job, src, src_first_row, x, y,
                               first + (int)(count * slice / slices),
                               first + (int)(count * (slice + 1) / slices));
    }
    __syncthreads();

    for (int step = slices / 2; step > 0; step /= 2) {
        if (slice < step) add_sum(&partial[me], &partial[me + step]);
        __syncthreads();
    }
    if (active && slice == 0) store_pixel(&job, &partial[me], dst + pixel * job.channels);
}

/* Largest power of two that gives each thread at least one source row. */
static int choose_slices(const ScaleJob *job)
{
    const int rows_per_pixel = job->src_h / job->dst_h;
    int slices = 1;
    while (slices * 2 <= rows_per_pixel && slices < BLOCK_THREADS) slices *= 2;
    return slices;
}

static void launch_shared_kernel(const ScaleJob *job, const uint8_t *src, int src_first_row,
                                 int begin, int rows, uint8_t *dst)
{
    const int slices = choose_slices(job);
    const int per_block = BLOCK_THREADS / slices;
    const int blocks = (int)(((int64_t)rows * job->dst_w + per_block - 1) / per_block);
    shared_kernel<<<blocks, BLOCK_THREADS>>>(*job, src, src_first_row, begin, rows, dst, slices);
}

static int compute_rows(const ScaleJob *job, const Options *options,
                        const uint8_t *src, int src_first_row,
                        int begin, int end, uint8_t *dst, Timings *timings)
{
    return gpu_compute(job, options, launch_shared_kernel, src, src_first_row,
                       begin, end, dst, timings);
}

int main(int argc, char **argv)
{
    return run_single_process(argc, argv, "scale_cuda_sharedmem", OPT_GPU_ROWS,
                              compute_rows, "1 GPU, shared memory");
}
