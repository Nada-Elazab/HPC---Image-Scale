/* Version 4: CUDA, one GPU thread per output pixel. */
#include "gpu_pixel_kernel.h"
#include "gpu_run.h"

static int compute_rows(const ScaleJob *job, const Options *options,
                        const uint8_t *src, int src_first_row,
                        int begin, int end, uint8_t *dst, Timings *timings)
{
    return gpu_compute(job, options, launch_pixel_kernel, src, src_first_row,
                       begin, end, dst, timings);
}

int main(int argc, char **argv)
{
    return run_single_process(argc, argv, "scale_cuda", OPT_GPU_ROWS, compute_rows, "1 GPU");
}
