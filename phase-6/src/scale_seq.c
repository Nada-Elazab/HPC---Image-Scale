/* Version 1: sequential. The baseline every other version is compared with. */
#include "app.h"

static int compute_rows(const ScaleJob *job, const Options *options,
                        const uint8_t *src, int src_first_row,
                        int begin, int end, uint8_t *dst, Timings *timings)
{
    const size_t stride = (size_t)job->dst_w * job->channels;
    const double start = now_seconds();
    int y;

    (void)options;
    for (y = begin; y < end; y++)
        scale_row(job, src, src_first_row, y, dst + (size_t)(y - begin) * stride);
    timings->compute += now_seconds() - start;
    return EXIT_OK;
}

int main(int argc, char **argv)
{
    return run_single_process(argc, argv, "scale_seq", 0, compute_rows, "1 thread");
}
