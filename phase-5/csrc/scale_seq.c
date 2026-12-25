#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#include "imgscale.h"

static void scaleImage(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    int newWidth,
    int newHeight,
    float scaleFactor
) {
    for (int y = 0; y < newHeight; y++) {
        for (int x = 0; x < newWidth; x++) {

            int startX = (int)(x / scaleFactor);
            int startY = (int)(y / scaleFactor);

            int endX = (int)((x + 1) / scaleFactor);
            int endY = (int)((y + 1) / scaleFactor);

            unsigned int sum[CHANNELS] = {0};
            int count = 0;

            for (int sy = startY; sy < endY && sy < height; sy++) {
                for (int sx = startX; sx < endX && sx < width; sx++) {

                    int srcIndex = (sy * width + sx) * CHANNELS;

                    for (int c = 0; c < CHANNELS; c++) {
                        sum[c] += inputImage[srcIndex + c];
                    }

                    count++;
                }
            }

            int dstIndex = (y * newWidth + x) * CHANNELS;

            for (int c = 0; c < CHANNELS; c++) {
                outputImage[dstIndex + c] =
                    (unsigned char)(sum[c] / count);
            }
        }
    }
}

int scale_seq(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    double* executionTime
) {
    // 1. Calculate output dimensions
    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        printf("Invalid scale factor or output dimensions!\n");
        return -1;
    }

    // 2. Measure scaling execution time
    clock_t start = clock();

    scaleImage(
        inputImage,
        outputImage,
        width,
        height,
        newWidth,
        newHeight,
        scaleFactor
    );

    clock_t end = clock();

    *executionTime = (double)(end - start) / CLOCKS_PER_SEC;

    return 0;
}
