#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#endif
#include "image_io.h"

#include "app.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#define process_id() _getpid()
#define file_stat _stat64
typedef struct _stat64 FileStat;
#define IS_FOLDER(mode) (((mode) & _S_IFMT) == _S_IFDIR)
#else
#include <unistd.h>
#define process_id() ((int)getpid())
#define file_stat stat
typedef struct stat FileStat;
#define IS_FOLDER(mode) S_ISDIR(mode)
#endif

/* Radiance HDR and Softimage PIC are not in the supported list. */
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_PIC
#define STBI_NO_STDIO
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#pragma warning(disable : 4505)
#endif
#include "../third_party/stb_image.h"
#include "../third_party/stb_image_write.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#define JPEG_QUALITY 95
/* stb_image_write counts bytes in int and doubles its buffers, so larger
 * outputs would overflow inside the library. */
#define MAX_OUTPUT_BYTES (1u << 30)

/* ---------- Loading ---------- */

static int read_file(const char *path, uint8_t **bytes, int *length)
{
    FileStat info;
    FILE *file;
    size_t got;

    if (file_stat(path, &info) != 0) {
        print_error("cannot open input '%s': %s", path, strerror(errno));
        return EXIT_FILE;
    }
    if (IS_FOLDER(info.st_mode)) {
        print_error("input '%s' is a folder, not an image", path);
        return EXIT_FILE;
    }
    if (info.st_size == 0) {
        print_error("input '%s' is empty", path);
        return EXIT_FILE;
    }
    if (info.st_size > INT_MAX) {
        print_error("input '%s' is larger than 2 GB", path);
        return EXIT_MEMORY;
    }
    file = fopen(path, "rb");
    if (!file) {
        print_error("cannot open input '%s': %s", path, strerror(errno));
        return EXIT_FILE;
    }
    *length = (int)info.st_size;
    *bytes = malloc((size_t)*length);
    if (!*bytes) {
        fclose(file);
        print_error("out of memory reading '%s'", path);
        return EXIT_MEMORY;
    }
    got = fread(*bytes, 1, (size_t)*length, file);
    fclose(file);
    if (got != (size_t)*length) {
        free(*bytes);
        *bytes = NULL;
        print_error("could not read all of '%s'", path);
        return EXIT_FILE;
    }
    return EXIT_OK;
}

/* Name of a common format that is recognised but not supported. */
static const char *unsupported_format(const uint8_t *b, int n)
{
    if (n >= 12 && !memcmp(b, "RIFF", 4) && !memcmp(b + 8, "WEBP", 4)) return "WebP";
    if (n >= 4 && (!memcmp(b, "II*\0", 4) || !memcmp(b, "MM\0*", 4))) return "TIFF";
    if (n >= 12 && !memcmp(b + 4, "ftyp", 4))
        return !memcmp(b + 8, "avif", 4) ? "AVIF" : "HEIC or video";
    if (n >= 4 && !memcmp(b, "%PDF", 4)) return "PDF";
    return NULL;
}

static unsigned read_uint(const uint8_t *p, int size, int little_endian)
{
    unsigned value = 0;
    int i;
    for (i = 0; i < size; i++)
        value = (value << 8) | p[little_endian ? size - 1 - i : i];
    return value;
}

/* Orientation tag inside a TIFF block, 1 (upright) if absent or damaged. */
static int tiff_orientation(const uint8_t *t, size_t n)
{
    int little;
    size_t offset, entries, i;

    if (n < 8) return 1;
    if (!memcmp(t, "II", 2)) little = 1;
    else if (!memcmp(t, "MM", 2)) little = 0;
    else return 1;
    offset = read_uint(t + 4, 4, little);
    if (offset > n - 2) return 1;
    entries = read_uint(t + offset, 2, little);
    offset += 2;
    for (i = 0; i < entries && n - offset >= 12; i++, offset += 12)
        if (read_uint(t + offset, 2, little) == 0x0112) {
            unsigned value = read_uint(t + offset + 8, 2, little);
            return value >= 1 && value <= 8 ? (int)value : 1;
        }
    return 1;
}

static int is_jpeg(const uint8_t *b, size_t n)
{
    return n >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF;
}

static int jpeg_orientation(const uint8_t *b, size_t n)
{
    size_t pos = 2;
    while (pos + 4 <= n && b[pos] == 0xFF) {
        const int marker = b[pos + 1];
        size_t size;
        if (marker == 0xFF) { pos++; continue; }      /* padding */
        if (marker == 0xDA || marker == 0xD9) break;  /* pixel data starts */
        size = read_uint(b + pos + 2, 2, 0);
        if (size < 2 || size > n - pos - 2) break;
        if (marker == 0xE1 && size >= 8 && !memcmp(b + pos + 4, "Exif\0\0", 6))
            return tiff_orientation(b + pos + 10, size - 8);
        pos += 2 + size;
    }
    return 1;
}

/* Turn the picture upright; the output file carries no orientation tag. */
static int apply_orientation(Image *image, int orientation)
{
    const int w = image->width, h = image->height, c = image->channels;
    const int swap = orientation >= 5;
    const int out_w = swap ? h : w, out_h = swap ? w : h;
    uint8_t *out;
    int x, y;

    if (orientation == 1) return EXIT_OK;
    out = malloc((size_t)w * h * c);
    if (!out) {
        print_error("out of memory rotating the image");
        return EXIT_MEMORY;
    }
    for (y = 0; y < out_h; y++)
        for (x = 0; x < out_w; x++) {
            int sx = swap ? y : x, sy = swap ? x : y;
            if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8)
                sx = w - 1 - sx;
            if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7)
                sy = h - 1 - sy;
            memcpy(out + ((size_t)y * out_w + x) * c,
                   image->data + ((size_t)sy * w + sx) * c, (size_t)c);
        }
    free(image->data);
    image->data = out;
    image->width = out_w;
    image->height = out_h;
    return EXIT_OK;
}

/* stb_image checks sizes before allocating and reports its limits as text. */
static int decode_failure(const char *path, const char *reason)
{
    if (!reason) reason = "unknown reason";
    print_error("cannot decode '%s' (%s)", path, reason);
    return strcmp(reason, "too large") && strcmp(reason, "outofmem") ? EXIT_FILE : EXIT_MEMORY;
}

int load_image(const char *path, Image *image)
{
    uint8_t *bytes = NULL;
    const char *name;
    int length = 0, status, orientation = 1;

    memset(image, 0, sizeof *image);
    status = read_file(path, &bytes, &length);
    if (status != EXIT_OK) return status;

    name = unsupported_format(bytes, length);
    if (name) {
        print_error("'%s' is a %s file, which is not supported", path, name);
        free(bytes);
        return EXIT_FILE;
    }
    if (stbi_is_16_bit_from_memory(bytes, length))
        print_warning("16-bit image is reduced to 8 bits per channel");

    image->data = stbi_load_from_memory(bytes, length, &image->width, &image->height,
                                        &image->channels, 0);
    if (!image->data) {
        status = decode_failure(path, stbi_failure_reason());
        free(bytes);
        return status;
    }
    if (is_jpeg(bytes, (size_t)length))
        orientation = jpeg_orientation(bytes, (size_t)length);
    free(bytes);
    status = apply_orientation(image, orientation);
    if (status != EXIT_OK) {
        free(image->data);
        image->data = NULL;
    }
    return status;
}

/* ---------- Saving ---------- */

typedef enum { FORMAT_NONE, FORMAT_PNG, FORMAT_JPEG, FORMAT_BMP, FORMAT_TGA } Format;

static Format format_from_path(const char *path)
{
    static const struct { const char *extension; Format format; } table[] = {
        {".png", FORMAT_PNG}, {".jpg", FORMAT_JPEG}, {".jpeg", FORMAT_JPEG},
        {".bmp", FORMAT_BMP}, {".tga", FORMAT_TGA},
    };
    const char *dot = strrchr(path, '.');
    size_t i, k;
    if (!dot) return FORMAT_NONE;
    for (i = 0; i < sizeof table / sizeof *table; i++) {
        const char *e = table[i].extension;
        for (k = 0; e[k] && tolower((unsigned char)dot[k]) == e[k]; k++) {}
        if (!e[k] && !dot[k]) return table[i].format;
    }
    return FORMAT_NONE;
}

static int same_file(const char *a, const char *b)
{
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION ia, ib;
    int same = 0;
    HANDLE ha = CreateFileA(a, 0, 7, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    HANDLE hb = CreateFileA(b, 0, 7, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (ha != INVALID_HANDLE_VALUE && hb != INVALID_HANDLE_VALUE
        && GetFileInformationByHandle(ha, &ia) && GetFileInformationByHandle(hb, &ib))
        same = ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber
            && ia.nFileIndexHigh == ib.nFileIndexHigh && ia.nFileIndexLow == ib.nFileIndexLow;
    if (ha != INVALID_HANDLE_VALUE) CloseHandle(ha);
    if (hb != INVALID_HANDLE_VALUE) CloseHandle(hb);
    return same;
#else
    struct stat ia, ib;
    return stat(a, &ia) == 0 && stat(b, &ib) == 0
        && ia.st_dev == ib.st_dev && ia.st_ino == ib.st_ino;
#endif
}

static char *temporary_path(const char *path)
{
    const size_t size = strlen(path) + 32;
    char *name = malloc(size);
    if (name) snprintf(name, size, "%s.tmp%d", path, process_id());
    return name;
}

static int replace_file(const char *from, const char *to)
{
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(from, to) == 0;
#endif
}

int check_output_path(const char *input, const char *output)
{
    FileStat info;
    FILE *probe;
    char *temporary;

    if (format_from_path(output) == FORMAT_NONE) {
        print_error("output '%s' must end in .png, .jpg, .jpeg, .bmp or .tga", output);
        return EXIT_FILE;
    }
    if (file_stat(output, &info) == 0 && IS_FOLDER(info.st_mode)) {
        print_error("output '%s' is a folder", output);
        return EXIT_FILE;
    }
    if (same_file(input, output)) {
        print_error("input and output are the same file; choose another output name");
        return EXIT_FILE;
    }
    /* Creating the temporary file now finds a missing or read-only folder
     * before any computation is spent. */
    temporary = temporary_path(output);
    if (!temporary) {
        print_error("out of memory");
        return EXIT_MEMORY;
    }
    probe = fopen(temporary, "wb");
    if (!probe) {
        print_error("cannot write output '%s': %s", output, strerror(errno));
        free(temporary);
        return EXIT_FILE;
    }
    fclose(probe);
    remove(temporary);
    free(temporary);
    return EXIT_OK;
}

int check_output_size(const char *output, int width, int height, int channels)
{
    const Format format = format_from_path(output);
    /* These formats store each side in 16 bits; stb would silently truncate. */
    if ((format == FORMAT_JPEG || format == FORMAT_TGA) && (width > 65535 || height > 65535)) {
        print_error("%dx%d is too large for this format (limit is 65535 per side); use .png",
                    width, height);
        return EXIT_FILE;
    }
    if (((uint64_t)width * channels + 4) * (uint64_t)height > MAX_OUTPUT_BYTES) {
        print_error("output %dx%d is too large to save; use a larger factor", width, height);
        return EXIT_MEMORY;
    }
    return EXIT_OK;
}

/* Copy without alpha, blended onto white. NULL when out of memory. */
static uint8_t *blend_on_white(const Image *image, int *had_transparency)
{
    const int c = image->channels, colours = c - 1;
    const size_t count = (size_t)image->width * image->height;
    uint8_t *out = malloc(count * colours);
    size_t i;
    int k;

    *had_transparency = 0;
    if (!out) return NULL;
    for (i = 0; i < count; i++) {
        const uint8_t *p = image->data + i * c;
        const int alpha = p[colours];
        if (alpha != 255) *had_transparency = 1;
        for (k = 0; k < colours; k++)
            out[i * colours + k] = (uint8_t)((p[k] * alpha + 255 * (255 - alpha) + 127) / 255);
    }
    return out;
}

typedef struct {
    FILE *file;
    int failed;
} Writer;

static void write_bytes(void *context, void *data, int size)
{
    Writer *writer = context;
    if (!writer->failed && fwrite(data, 1, (size_t)size, writer->file) != (size_t)size)
        writer->failed = 1;
}

int save_image(const char *path, const Image *image)
{
    const Format format = format_from_path(path);
    const int w = image->width, h = image->height;
    int c = image->channels, ok = 0, transparent;
    const uint8_t *pixels = image->data;
    uint8_t *flat = NULL;
    char *temporary = temporary_path(path);
    Writer writer = {NULL, 0};

    if ((format == FORMAT_JPEG || format == FORMAT_BMP) && c % 2 == 0) {
        flat = blend_on_white(image, &transparent);
        pixels = flat;
        c--;
        if (flat && transparent)
            print_warning("this format has no transparency; blending onto white");
    }
    if (!temporary || !pixels) {
        print_error("out of memory saving the image");
        free(flat);
        free(temporary);
        return EXIT_MEMORY;
    }
    writer.file = fopen(temporary, "wb");
    if (writer.file) {
        if (format == FORMAT_PNG) ok = stbi_write_png_to_func(write_bytes, &writer, w, h, c, pixels, w * c);
        if (format == FORMAT_JPEG) ok = stbi_write_jpg_to_func(write_bytes, &writer, w, h, c, pixels, JPEG_QUALITY);
        if (format == FORMAT_BMP) ok = stbi_write_bmp_to_func(write_bytes, &writer, w, h, c, pixels);
        if (format == FORMAT_TGA) ok = stbi_write_tga_to_func(write_bytes, &writer, w, h, c, pixels);
        if (fclose(writer.file) != 0 || writer.failed) ok = 0;
        if (ok) ok = replace_file(temporary, path);
        if (!ok) remove(temporary);
    }
    free(flat);
    free(temporary);
    if (!ok) {
        print_error("could not write output '%s' (disk full, or file in use?)", path);
        return EXIT_FILE;
    }
    return EXIT_OK;
}
