/* Which rows each worker owns. */
#ifndef PARTITION_H
#define PARTITION_H

#include "scale_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Split `total` rows into `parts` blocks whose sizes differ by at most one.
 * Blocks are empty when there are more parts than rows. */
void block_range(int total, int parts, int index, int *begin, int *end);

/* Source rows [*src_begin, *src_end) needed for output rows [begin, end). */
void needed_source_rows(const ScaleJob *job, int begin, int end,
                        int *src_begin, int *src_end);

#ifdef __cplusplus
}
#endif
#endif
