/* Version 6: MPI between processes; inside each, the GPU and OpenMP threads
 * work on different rows at the same time. */
#include "gpu_pixel_kernel.h"
#include "gpu_run.h"
#include "mpi_app.h"
#include "omp_threads.h"

static int compute_rows(const ScaleJob *job, const Options *options,
                        const uint8_t *src, int src_first_row,
                        int begin, int end, uint8_t *dst, Timings *timings)
{
    const size_t stride = (size_t)job->dst_w * job->channels;
    /* Rounded up, so that a small share still gives the GPU some work. */
    const int gpu_rows = (int)(((int64_t)(end - begin) * options->gpu_share + 99) / 100);
    const int split = begin + gpu_rows;
    Timings gpu_timings = {0};
    GpuBuffers gpu = {0};
    int status = EXIT_OK;
    double start = now_seconds();

    if (gpu_rows > 0) {
        status = gpu_open(job, options, begin, split, &gpu);
        timings->setup += now_seconds() - start;
        if (status != EXIT_OK) return status;
    }

    start = now_seconds();
#pragma omp parallel num_threads(options->threads)
    {
        /* The master thread owns the GPU, because CUDA remembers the selected
         * device per thread. It joins the CPU rows when the GPU is done. */
#pragma omp master
        if (gpu_rows > 0)
            status = gpu_scale_rows(job, &gpu, launch_pixel_kernel, src, src_first_row,
                                    begin, split, dst, &gpu_timings);
#pragma omp for schedule(dynamic)
        for (int y = split; y < end; y++)
            scale_row(job, src, src_first_row, y, dst + (size_t)(y - begin) * stride);
    }
    /* GPU copies overlap with CPU work, so they are part of compute here. */
    timings->compute += now_seconds() - start;
    gpu_close(&gpu);
    return status;
}

int main(int argc, char **argv)
{
    return run_mpi(argc, argv, "scale_mpi_omp_cuda",
                   OPT_THREADS | OPT_GPU_SHARE | OPT_GPU_ROWS, compute_rows, choose_threads);
}
