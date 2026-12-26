/* How many OpenMP threads each MPI rank should use. */
#ifndef OMP_THREADS_H
#define OMP_THREADS_H

#include "app.h"

#include <omp.h>
#include <stdlib.h>

/* --threads wins, then OMP_NUM_THREADS. Otherwise the ranks on one machine
 * share its cores, so that they do not all start one thread per core. */
static int choose_threads(const Options *options)
{
    int threads;
    if (options->threads > 0) return options->threads;
    if (getenv("OMP_NUM_THREADS")) return omp_get_max_threads();
    threads = omp_get_num_procs() / options->local_size;
    return threads > 0 ? threads : 1;
}

#endif
