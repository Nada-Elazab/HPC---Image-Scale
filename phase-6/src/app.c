#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "app.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static void print_message(const char *kind, const char *format, va_list args)
{
    char text[1024];
    vsnprintf(text, sizeof text, format, args);
    fprintf(stderr, "%s: %s\n", kind, text);
    fflush(stderr);
}

void print_error(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    print_message("error", format, args);
    va_end(args);
}

void print_warning(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    print_message("warning", format, args);
    va_end(args);
}

double now_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER count, frequency;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&frequency);
    return (double)count.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#endif
}

static void print_usage(FILE *out, const char *program, int allowed)
{
    fprintf(out,
            "Usage: %s <input> <output> <factor> [options]\n"
            "  input   JPEG, PNG, BMP, TGA, GIF (first frame), PSD or PNM\n"
            "  output  .png, .jpg, .jpeg, .bmp or .tga\n"
            "  factor  how many times smaller, 1 or more (10 turns 4000 into 400)\n"
            "Options:\n", program);
    if (allowed & OPT_THREADS)
        fprintf(out, "  --threads N    OpenMP threads per process (1 to 1024)\n");
    if (allowed & OPT_GPU_SHARE)
        fprintf(out, "  --gpu-share P  percent of rows computed on the GPU (0 to 100, default 90)\n");
    if (allowed & OPT_GPU_ROWS)
        fprintf(out, "  --gpu-rows N   most output rows sent to the GPU at once\n");
    fprintf(out, "  --help         show this text\n");
    fflush(out);
}

static int parse_factor(const char *text, double *factor)
{
    char *end;
    /* strtod also accepts hexadecimal, which is surely a typing mistake here. */
    if (strpbrk(text, "xX")) return 0;
    errno = 0;
    *factor = strtod(text, &end);
    return end != text && *end == '\0' && isfinite(*factor) && *factor >= 1.0;
}

static int parse_integer(const char *text, int low, int high, int *value)
{
    char *end;
    long parsed;
    errno = 0;
    parsed = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno || parsed < low || parsed > high) return 0;
    *value = (int)parsed;
    return 1;
}

/* "-2" is a bad factor, not an unknown option. */
static int looks_like_option(const char *text)
{
    return text[0] == '-' && text[1] != '\0' && !strchr("0123456789.", text[1]);
}

int parse_options(int argc, char **argv, const char *program, int allowed,
                  int quiet, Options *options)
{
    const struct { const char *name; int flag, low, high; int *value; } known[] = {
        {"--threads", OPT_THREADS, 1, 1024, &options->threads},
        {"--gpu-share", OPT_GPU_SHARE, 0, 100, &options->gpu_share},
        {"--gpu-rows", OPT_GPU_ROWS, 1, 1 << 24, &options->gpu_rows},
    };
    const char *positional[3] = {NULL, NULL, NULL};
    int count = 0, i;
    size_t k;

    memset(options, 0, sizeof *options);
    options->program = program;
    options->gpu_share = 90;
    options->local_size = 1;

    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            if (!quiet) print_usage(stdout, program, allowed);
            return STATUS_HELP;
        }

    for (i = 1; i < argc; i++) {
        if (!looks_like_option(argv[i])) {
            if (count == 3) {
                if (!quiet) print_error("unexpected argument '%s'", argv[i]);
                goto usage;
            }
            positional[count++] = argv[i];
            continue;
        }
        for (k = 0; k < sizeof known / sizeof *known; k++)
            if ((allowed & known[k].flag) && !strcmp(argv[i], known[k].name)) break;
        if (k == sizeof known / sizeof *known) {
            if (!quiet) print_error("unknown option '%s'", argv[i]);
            goto usage;
        }
        if (i + 1 == argc) {
            if (!quiet) print_error("%s needs a value", argv[i]);
            goto usage;
        }
        if (!parse_integer(argv[++i], known[k].low, known[k].high, known[k].value)) {
            if (!quiet)
                print_error("%s must be a whole number from %d to %d, got '%s'",
                            known[k].name, known[k].low, known[k].high, argv[i]);
            return EXIT_USAGE;
        }
    }
    if (count < 3) {
        if (!quiet) print_error("expected an input, an output and a factor");
        goto usage;
    }
    if (!parse_factor(positional[2], &options->factor)) {
        if (!quiet)
            print_error("factor must be a number of 1 or more, got '%s'", positional[2]);
        return EXIT_USAGE;
    }
    options->input = positional[0];
    options->output = positional[1];
    return EXIT_OK;

usage:
    if (!quiet) print_usage(stderr, program, allowed);
    return EXIT_USAGE;
}

static int output_size(int size, double factor)
{
    /* The small term keeps decimal rounding from losing a pixel: 11 / 1.1. */
    double scaled = floor((double)size / factor + 1e-9);
    if (scaled < 1.0) return 1;
    return scaled > (double)size ? size : (int)scaled;
}

void plan_job(const Image *image, double factor, ScaleJob *job)
{
    job->src_w = image->width;
    job->src_h = image->height;
    job->dst_w = output_size(image->width, factor);
    job->dst_h = output_size(image->height, factor);
    job->channels = image->channels;
    job->weight_by_alpha = image->channels % 2 == 0
        && (job->dst_w != job->src_w || job->dst_h != job->src_h);
    if (image->width / factor + 1e-9 < 1.0 || image->height / factor + 1e-9 < 1.0)
        print_warning("factor %g is larger than the %dx%d image; using at least 1 pixel per side",
                      factor, image->width, image->height);
}

int open_input(const Options *options, Image *image, ScaleJob *job, Timings *timings)
{
    double start = now_seconds();
    int status = check_output_path(options->input, options->output);
    if (status == EXIT_OK) status = load_image(options->input, image);
    if (status != EXIT_OK) return status;
    plan_job(image, options->factor, job);
    timings->load = now_seconds() - start;
    return check_output_size(options->output, job->dst_w, job->dst_h, job->channels);
}

int finish_output(const Options *options, const ScaleJob *job, uint8_t *pixels,
                  Timings *timings, double started, const char *workers)
{
    double start = now_seconds();
    Image result;
    int status;

    result.width = job->dst_w;
    result.height = job->dst_h;
    result.channels = job->channels;
    result.data = pixels;
    status = save_image(options->output, &result);
    if (status != EXIT_OK) return status;
    timings->save = now_seconds() - start;
    timings->total = now_seconds() - started;

    printf("%s: %dx%d -> %dx%d, %d channel(s), factor %g, %s\n",
           options->program, job->src_w, job->src_h, job->dst_w, job->dst_h,
           job->channels, options->factor, workers);
    printf("seconds: load=%.6f setup=%.6f transfer=%.6f compute=%.6f save=%.6f total=%.6f\n",
           timings->load, timings->setup, timings->transfer, timings->compute,
           timings->save, timings->total);
    fflush(stdout);
    return EXIT_OK;
}

int run_single_process(int argc, char **argv, const char *program, int allowed,
                       ComputeRows compute, const char *workers)
{
    const double started = now_seconds();
    Options options;
    Timings timings = {0};
    Image image = {0};
    ScaleJob job;
    uint8_t *pixels = NULL;
    int status = parse_options(argc, argv, program, allowed, 0, &options);

    if (status == STATUS_HELP) return EXIT_OK;
    if (status != EXIT_OK) return status;

    status = open_input(&options, &image, &job, &timings);
    if (status == EXIT_OK) {
        pixels = malloc((size_t)job.dst_w * job.dst_h * job.channels);
        if (!pixels) {
            print_error("out of memory for the output image");
            status = EXIT_MEMORY;
        }
    }
    if (status == EXIT_OK)
        status = compute(&job, &options, image.data, 0, 0, job.dst_h, pixels, &timings);
    if (status == EXIT_OK)
        status = finish_output(&options, &job, pixels, &timings, started, workers);
    free(pixels);
    free(image.data);
    return status;
}
