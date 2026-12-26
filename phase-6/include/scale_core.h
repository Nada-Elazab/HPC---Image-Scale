/* The only copy of the pixel arithmetic, compiled for both CPU and GPU.
 *
 * Coordinates are multiplied by the output size, so every overlap between a
 * source pixel and an output pixel is a whole number. No floating point is
 * used, which is why all six versions produce identical bytes.
 */
#ifndef SCALE_CORE_H
#define SCALE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define SCALE_FN static __inline__ __host__ __device__
#else
#define SCALE_FN static inline
#endif

typedef struct {
    int src_w, src_h;
    int dst_w, dst_h;
    int channels;        /* 1 grey, 2 grey+alpha, 3 RGB, 4 RGBA */
    int weight_by_alpha; /* 0 when there is no alpha, or when copying 1:1 */
} ScaleJob;

typedef struct {
    uint64_t channel[4];
} PixelSum;

/* Source cells [*first, *last) that touch output cell `pos`. */
SCALE_FN void source_span(int pos, int src, int dst, int *first, int *last)
{
    *first = (int)((int64_t)pos * src / dst);
    *last = (int)((((int64_t)pos + 1) * src + dst - 1) / dst);
}

/* Length shared by source cell `i` and output cell `pos`. */
SCALE_FN uint64_t overlap(int i, int pos, int src, int dst)
{
    int64_t left = (int64_t)i * dst, right = left + dst;
    int64_t out_left = (int64_t)pos * src, out_right = out_left + src;
    if (left < out_left) left = out_left;
    if (right > out_right) right = out_right;
    return (uint64_t)(right - left);
}

SCALE_FN PixelSum empty_sum(void)
{
    PixelSum s;
    s.channel[0] = s.channel[1] = s.channel[2] = s.channel[3] = 0;
    return s;
}

SCALE_FN void add_sum(PixelSum *a, const PixelSum *b)
{
    int c;
    for (c = 0; c < 4; c++) a->channel[c] += b->channel[c];
}

/* Weighted sum of source rows [row_begin, row_end) for output pixel (x, y).
 * `src` starts at source row `src_first_row`. An empty range gives zero. */
SCALE_FN PixelSum sum_rows(const ScaleJob *job, const uint8_t *src,
                           int src_first_row, int x, int y,
                           int row_begin, int row_end)
{
    const int channels = job->channels;
    const size_t stride = (size_t)job->src_w * channels;
    PixelSum total = empty_sum();
    int col_begin, col_end, row, col, c;

    source_span(x, job->src_w, job->dst_w, &col_begin, &col_end);
    for (row = row_begin; row < row_end; row++) {
        const uint64_t wy = overlap(row, y, job->src_h, job->dst_h);
        const uint8_t *p = src + (size_t)(row - src_first_row) * stride
                               + (size_t)col_begin * channels;
        PixelSum line = empty_sum();
        for (col = col_begin; col < col_end; col++, p += channels) {
            const uint64_t wx = overlap(col, x, job->src_w, job->dst_w);
            if (job->weight_by_alpha) {
                const uint64_t wa = wx * p[channels - 1];
                for (c = 0; c < channels - 1; c++) line.channel[c] += wa * p[c];
                line.channel[channels - 1] += wa;
            } else {
                for (c = 0; c < channels; c++) line.channel[c] += wx * p[c];
            }
        }
        for (c = 0; c < channels; c++) total.channel[c] += wy * line.channel[c];
    }
    return total;
}

/* Divide the sums, rounding to nearest, and store the output pixel. */
SCALE_FN void store_pixel(const ScaleJob *job, const PixelSum *sum, uint8_t *out)
{
    const uint64_t area = (uint64_t)job->src_w * (uint64_t)job->src_h;
    const int channels = job->channels;
    const int colours = job->weight_by_alpha ? channels - 1 : channels;
    const uint64_t divisor = job->weight_by_alpha ? sum->channel[channels - 1] : area;
    int c;

    for (c = 0; c < colours; c++)
        out[c] = divisor ? (uint8_t)((sum->channel[c] + divisor / 2) / divisor) : 0;
    if (job->weight_by_alpha)
        out[channels - 1] = (uint8_t)((sum->channel[channels - 1] + area / 2) / area);
}

SCALE_FN void scale_pixel(const ScaleJob *job, const uint8_t *src,
                          int src_first_row, int x, int y, uint8_t *out)
{
    int row_begin, row_end;
    PixelSum sum;
    source_span(y, job->src_h, job->dst_h, &row_begin, &row_end);
    sum = sum_rows(job, src, src_first_row, x, y, row_begin, row_end);
    store_pixel(job, &sum, out);
}

/* One full output row, used by every CPU version. */
SCALE_FN void scale_row(const ScaleJob *job, const uint8_t *src,
                        int src_first_row, int y, uint8_t *out)
{
    int x;
    for (x = 0; x < job->dst_w; x++)
        scale_pixel(job, src, src_first_row, x, y, out + (size_t)x * job->channels);
}

#endif
