
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4

void scaleImage(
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

int main() {

    int width, height, original_channels;
    float scaleFactor = 0.1f;

    // 1. Read PNG image
    unsigned char* inputImage = stbi_load(
        "input.png",
        &width,
        &height,
        &original_channels,
        CHANNELS
    );

    if (inputImage == NULL) {
        printf("Image loading failed: %s\n", stbi_failure_reason());
        return EXIT_FAILURE;
    }

    // 2. Calculate output dimensions
    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        printf("Invalid scale factor or output dimensions!\n");
        stbi_image_free(inputImage);
        return EXIT_FAILURE;
    }

    // 3. Allocate output image
    size_t outputSize =
        (size_t)newWidth * newHeight * CHANNELS;

    unsigned char* outputImage = malloc(outputSize);

    if (outputImage == NULL) {
        printf("Memory allocation failed!\n");
        stbi_image_free(inputImage);
        return EXIT_FAILURE;
    }

    // 4. Measure scaling execution time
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

    double executionTime =
        (double)(end - start) / CLOCKS_PER_SEC;

    // 5. Save output PNG
    if (!stbi_write_png(
        "output.png",
        newWidth,
        newHeight,
        CHANNELS,
        outputImage,
        newWidth * CHANNELS
    )) {
        printf("Error saving image!\n");

        free(outputImage);
        stbi_image_free(inputImage);

        return EXIT_FAILURE;
    }

    // 6. Print results
    printf("Original image: %d x %d\n", width, height);
    printf("Scaled image: %d x %d\n", newWidth, newHeight);
    printf("Execution time: %.6f seconds\n", executionTime);

    // 7. Free memory
    stbi_image_free(inputImage);
    free(outputImage);

    return EXIT_SUCCESS;
}
