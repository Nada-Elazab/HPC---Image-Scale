#include "mpi_app.h"

#include "partition.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int begin, end;         /* output rows */
    int src_begin, src_end; /* source rows needed for them */
} RowBlock;

static RowBlock block_for(const ScaleJob *job, int ranks, int rank)
{
    RowBlock b;
    block_range(job->dst_h, ranks, rank, &b.begin, &b.end);
    needed_source_rows(job, b.begin, b.end, &b.src_begin, &b.src_end);
    return b;
}

/* Every rank learns the worst status, so all of them stop together instead of
 * some waiting forever for a rank that failed. */
static int worst_status(int status)
{
    int worst;
    MPI_Allreduce(&status, &worst, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return worst;
}

/* Send each rank its source rows. With fractional factors neighbouring ranks
 * need the same boundary row. MPI_Scatterv may not read a location twice, but
 * separate sends may. */
static int distribute(const ScaleJob *job, const Image *image, uint8_t *local,
                      RowBlock mine, int rank, int ranks, MPI_Datatype src_row)
{
    const size_t stride = (size_t)job->src_w * job->channels;
    MPI_Request *requests;
    int r, count = 0;

    if (rank != 0) {
        if (mine.src_end > mine.src_begin)
            MPI_Recv(local, mine.src_end - mine.src_begin, src_row, 0, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        return EXIT_OK;
    }
    requests = malloc(sizeof *requests * (size_t)ranks);
    if (!requests) {
        /* The other ranks are already waiting in MPI_Recv. */
        print_error("out of memory distributing the image");
        MPI_Abort(MPI_COMM_WORLD, EXIT_MEMORY);
        return EXIT_MEMORY;
    }
    for (r = 1; r < ranks; r++) {
        const RowBlock b = block_for(job, ranks, r);
        if (b.src_end > b.src_begin)
            MPI_Isend(image->data + (size_t)b.src_begin * stride, b.src_end - b.src_begin,
                      src_row, r, 0, MPI_COMM_WORLD, &requests[count++]);
    }
    MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    free(requests);
    return EXIT_OK;
}

/* Everything after the arguments are known to be valid. */
static int scale_with_mpi(Options *options, ComputeRows compute, const char *workers,
                          int rank, int ranks, double started)
{
    Image image = {0};
    ScaleJob job = {0};
    Timings timings = {0}, slowest = {0};
    MPI_Datatype src_row, dst_row;
    RowBlock mine;
    uint8_t *source = NULL, *output = NULL;
    int *counts = NULL, *offsets = NULL;
    int status = EXIT_OK, r;
    double start;

    if (rank == 0) status = open_input(options, &image, &job, &timings);
    status = worst_status(status);
    if (status != EXIT_OK) {
        free(image.data);
        return status;
    }
    MPI_Bcast(&job, (int)sizeof job, MPI_BYTE, 0, MPI_COMM_WORLD);

    /* One extra byte, because malloc(0) may return NULL for idle ranks. */
    mine = block_for(&job, ranks, rank);
    if (rank == 0) {
        output = malloc((size_t)job.dst_h * job.dst_w * job.channels);
        counts = malloc(sizeof *counts * (size_t)ranks);
        offsets = malloc(sizeof *offsets * (size_t)ranks);
        if (!output || !counts || !offsets) status = EXIT_MEMORY;
    } else {
        source = malloc((size_t)(mine.src_end - mine.src_begin) * job.src_w * job.channels + 1);
        output = malloc((size_t)(mine.end - mine.begin) * job.dst_w * job.channels + 1);
        if (!source || !output) status = EXIT_MEMORY;
    }
    if (status != EXIT_OK) print_error("rank %d is out of memory", rank);
    status = worst_status(status);

    if (status == EXIT_OK) {
        /* Counting whole rows keeps the counts far below the int limit. */
        MPI_Type_contiguous(job.src_w * job.channels, MPI_BYTE, &src_row);
        MPI_Type_contiguous(job.dst_w * job.channels, MPI_BYTE, &dst_row);
        MPI_Type_commit(&src_row);
        MPI_Type_commit(&dst_row);

        start = now_seconds();
        distribute(&job, &image, source, mine, rank, ranks, src_row);
        timings.transfer += now_seconds() - start;

        /* Rank 0 reads the original image and writes its rows in place. */
        if (mine.end > mine.begin)
            status = compute(&job, options, rank == 0 ? image.data : source,
                             mine.src_begin, mine.begin, mine.end, output, &timings);
        status = worst_status(status);

        if (status == EXIT_OK) {
            start = now_seconds();
            if (rank == 0) {
                for (r = 0; r < ranks; r++) {
                    const RowBlock b = block_for(&job, ranks, r);
                    counts[r] = b.end - b.begin;
                    offsets[r] = b.begin;
                }
                MPI_Gatherv(MPI_IN_PLACE, 0, dst_row, output, counts, offsets, dst_row,
                            0, MPI_COMM_WORLD);
            } else {
                MPI_Gatherv(output, mine.end - mine.begin, dst_row, NULL, NULL, NULL,
                            dst_row, 0, MPI_COMM_WORLD);
            }
            timings.transfer += now_seconds() - start;

            /* Report the slowest rank: that is what the user waits for. */
            MPI_Reduce(&timings, &slowest, (int)(sizeof timings / sizeof(double)),
                       MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0)
                status = finish_output(options, &job, output, &slowest, started, workers);
            status = worst_status(status);
        }
        MPI_Type_free(&src_row);
        MPI_Type_free(&dst_row);
    }
    free(counts);
    free(offsets);
    free(source);
    free(output);
    free(image.data);
    return status;
}

int run_mpi(int argc, char **argv, const char *program, int allowed,
            ComputeRows compute, ChooseThreads choose_threads)
{
    const double started = now_seconds();
    char workers[96];
    Options options;
    MPI_Comm local;
    int provided, rank, ranks, status;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (choose_threads && provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) print_error("this MPI library does not support threads");
        MPI_Finalize();
        return EXIT_USAGE;
    }

    status = parse_options(argc, argv, program, allowed, rank != 0, &options);
    if (status == EXIT_OK) {
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
        MPI_Comm_rank(local, &options.local_rank);
        MPI_Comm_size(local, &options.local_size);
        MPI_Comm_free(&local);
        if (choose_threads) {
            options.threads = choose_threads(&options);
            snprintf(workers, sizeof workers, "%d MPI rank(s) x %d thread(s)",
                     ranks, options.threads);
        } else {
            snprintf(workers, sizeof workers, "%d MPI rank(s)", ranks);
        }
        status = scale_with_mpi(&options, compute, workers, rank, ranks, started);
    }
    MPI_Finalize();
    return status == STATUS_HELP ? EXIT_OK : status;
}
