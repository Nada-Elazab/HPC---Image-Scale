/* Parts shared by all six programs: arguments, messages, timing, and the
 * common flow of the programs that do not use MPI. */
#ifndef APP_H
#define APP_H

#include "image_io.h"
#include "scale_core.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    EXIT_OK = 0,
    EXIT_USAGE = 2,
    EXIT_FILE = 3,
    EXIT_MEMORY = 4,
    EXIT_GPU = 5,
    STATUS_HELP = 100 /* internal: help was printed, stop with EXIT_OK */
};

/* Options a program accepts. */
enum { OPT_THREADS = 1, OPT_GPU_ROWS = 2, OPT_GPU_SHARE = 4 };

typedef struct {
    const char *program;
    const char *input, *output;
    double factor;
    int threads;   /* 0 = choose automatically */
    int gpu_rows;  /* most output rows per GPU band, 0 = as many as fit */
    int gpu_share; /* percentage of rows computed on the GPU */
    int local_rank, local_size; /* position among MPI ranks on this machine */
} Options;

typedef struct {
    double load, setup, transfer, compute, save, total;
} Timings;

/* Computes output rows [begin, end) into `dst`, which starts at row `begin`.
 * `src` starts at source row `src_first_row`. Adds to setup, transfer and
 * compute in `timings`. Returns an exit code. */
typedef int (*ComputeRows)(const ScaleJob *job, const Options *options,
                           const uint8_t *src, int src_first_row,
                           int begin, int end, uint8_t *dst, Timings *timings);

void print_error(const char *format, ...);
void print_warning(const char *format, ...);
double now_seconds(void);

/* `quiet` hides messages, so only one MPI rank reports a usage mistake. */
int parse_options(int argc, char **argv, const char *program, int allowed,
                  int quiet, Options *options);

/* Fills in output sizes; warns when a side is clamped to one pixel. */
void plan_job(const Image *image, double factor, ScaleJob *job);

/* Check paths, load the input and plan the job. */
int open_input(const Options *options, Image *image, ScaleJob *job, Timings *timings);

/* Save and print the report. */
int finish_output(const Options *options, const ScaleJob *job, uint8_t *pixels,
                  Timings *timings, double started, const char *workers);

/* Whole program for the versions without MPI. */
int run_single_process(int argc, char **argv, const char *program, int allowed,
                       ComputeRows compute, const char *workers);

#ifdef __cplusplus
}
#endif
#endif
