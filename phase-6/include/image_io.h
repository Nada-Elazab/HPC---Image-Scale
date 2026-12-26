/* Loading and saving images. Every failure prints a message and returns an
 * exit code from app.h. */
#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int width, height, channels;
    uint8_t *data; /* release with free() */
} Image;

int load_image(const char *path, Image *image);

/* Checks that need only the paths, so mistakes are reported before any work. */
int check_output_path(const char *input, const char *output);

/* Checks that the format can hold an image of this size. */
int check_output_size(const char *output, int width, int height, int channels);

/* Writes to a temporary file and renames it, so no partial output is left. */
int save_image(const char *path, const Image *image);

#ifdef __cplusplus
}
#endif
#endif
