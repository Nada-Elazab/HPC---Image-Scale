/* GPU steps shared by the CUDA versions: choose a device, allocate, and
 * process the rows in bands that fit in its memory. */
#ifndef GPU_RUN_H
#define GPU_RUN_H

#include "app.h"

typedef struct {
    uint8_t *src, *dst; /* device memory */
    int band_rows;      /* output rows per band */
} GpuBuffers;

/* Starts the kernel for output rows [begin, begin + rows). `src` starts at
 * source row `src_first_row` and `dst` at output row `begin`. */
typedef void (*LaunchKernel)(const ScaleJob *job, const uint8_t *src, int src_first_row,
                             int begin, int rows, uint8_t *dst);

int gpu_open(const ScaleJob *job, const Options *options, int begin, int end,
             GpuBuffers *gpu);
int gpu_scale_rows(const ScaleJob *job, const GpuBuffers *gpu, LaunchKernel launch,
                   const uint8_t *src, int src_first_row, int begin, int end,
                   uint8_t *dst, Timings *timings);
void gpu_close(GpuBuffers *gpu);

/* The three steps above in order. */
int gpu_compute(const ScaleJob *job, const Options *options, LaunchKernel launch,
                const uint8_t *src, int src_first_row, int begin, int end,
                uint8_t *dst, Timings *timings);

#endif
