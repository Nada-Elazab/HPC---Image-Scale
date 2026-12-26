/* Common flow of the MPI programs: rank 0 loads, rows are distributed,
 * every rank computes its own rows, rank 0 collects and saves. */
#ifndef MPI_APP_H
#define MPI_APP_H

#include "app.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Number of OpenMP threads for this rank; NULL for programs without OpenMP. */
typedef int (*ChooseThreads)(const Options *options);

int run_mpi(int argc, char **argv, const char *program, int allowed,
            ComputeRows compute, ChooseThreads choose_threads);

#ifdef __cplusplus
}
#endif
#endif
