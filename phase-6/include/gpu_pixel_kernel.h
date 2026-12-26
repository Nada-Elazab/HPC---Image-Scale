/* One GPU thread per output pixel. Used by scale_cuda and scale_mpi_omp_cuda. */
#ifndef GPU_PIXEL_KERNEL_H
#define GPU_PIXEL_KERNEL_H

#include "scale_core.h"

#include <cuda_runtime.h>

#define PIXEL_BLOCK_THREADS 256

__global__ void pixel_kernel(ScaleJob job, const uint8_t *src, int src_first_row,
                             int begin, int rows, uint8_t *dst)
{
    const int64_t pixel = (int64_t)blockIdx.x * PIXEL_BLOCK_THREADS + threadIdx.x;
    if (pixel >= (int64_t)rows * job.dst_w) return;
    scale_pixel(&job, src, src_first_row, (int)(pixel % job.dst_w),
                begin + (int)(pixel / job.dst_w), dst + pixel * job.channels);
}

/* Pixels are numbered in one dimension: a 2D launch allows only 65535 blocks
 * vertically, which very tall images would exceed. */
static void launch_pixel_kernel(const ScaleJob *job, const uint8_t *src, int src_first_row,
                                int begin, int rows, uint8_t *dst)
{
    const int64_t pixels = (int64_t)rows * job->dst_w;
    const int blocks = (int)((pixels + PIXEL_BLOCK_THREADS - 1) / PIXEL_BLOCK_THREADS);
    pixel_kernel<<<blocks, PIXEL_BLOCK_THREADS>>>(*job, src, src_first_row, begin, rows, dst);
}

#endif
