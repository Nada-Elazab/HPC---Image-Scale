#include "partition.h"

void block_range(int total, int parts, int index, int *begin, int *end)
{
    int base = total / parts, extra = total % parts;
    *begin = index * base + (index < extra ? index : extra);
    *end = *begin + base + (index < extra ? 1 : 0);
}

void needed_source_rows(const ScaleJob *job, int begin, int end,
                        int *src_begin, int *src_end)
{
    int unused;
    if (begin >= end) {
        *src_begin = *src_end = 0;
        return;
    }
    source_span(begin, job->src_h, job->dst_h, src_begin, &unused);
    source_span(end - 1, job->src_h, job->dst_h, &unused, src_end);
}
