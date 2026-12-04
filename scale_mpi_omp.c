
#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4

void scaleImage(
    const unsigned char* inputImage,
    unsigned char* localOutput,
    int width,
    int height,
    int newWidth,
    float scaleFactor,
    int startRow,
    int endRow
) {
    #pragma omp parallel for schedule(static)
    for (int y = startRow; y < endRow; y++) {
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

                    for (int c = 0; c < CHANNELS; c++)
                        sum[c] += inputImage[srcIndex + c];

                    count++;
                }
            }

            int dstIndex =
                ((y - startRow) * newWidth + x) * CHANNELS;

            for (int c = 0; c < CHANNELS; c++)
                localOutput[dstIndex + c] =
                    (unsigned char)(sum[c] / count);
        }
    }
}

int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int width = 0, height = 0;
    int newWidth, newHeight;
    int loadOK = 1;

    float scaleFactor = 0.1f;

    unsigned char* inputImage = NULL;
    unsigned char* outputImage = NULL;
    unsigned char* localOutput = NULL;

    // 1. Root process reads the image
    if (rank == 0) {
        int original_channels;

        inputImage = stbi_load(
            "input.png",
            &width,
            &height,
            &original_channels,
            CHANNELS
        );

        if (inputImage == NULL) {
            printf("Image loading failed: %s\n",
                   stbi_failure_reason());
            loadOK = 0;
        }
    }

    MPI_Bcast(&loadOK, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!loadOK) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // 2. Broadcast image dimensions
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Bcast(&scaleFactor, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

    newWidth = (int)(width * scaleFactor);
    newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        if (rank == 0)
            printf("Invalid scale factor or output dimensions!\n");

        if (rank == 0)
            stbi_image_free(inputImage);

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // 3. Allocate input buffer on other processes
    if (rank != 0) {
        inputImage = malloc(
            (size_t)width * height * CHANNELS
        );
    }

    if (inputImage == NULL) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // 4. Distribute the input image
    MPI_Bcast(
        inputImage,
        width * height * CHANNELS,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    // 5. Divide output rows among MPI processes
    int startRow = rank * newHeight / size;
    int endRow = (rank + 1) * newHeight / size;

    int localRows = endRow - startRow;

    localOutput = malloc(
        (size_t)localRows * newWidth * CHANNELS
    );

    if (localOutput == NULL) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (rank == 0) {
        outputImage = malloc(
            (size_t)newWidth * newHeight * CHANNELS
        );

        if (outputImage == NULL)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // 6. Prepare MPI_Gatherv information
    int* counts = malloc(size * sizeof(int));
    int* displacements = malloc(size * sizeof(int));

    if (counts == NULL || displacements == NULL)
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

    for (int p = 0; p < size; p++) {
        int first = p * newHeight / size;
        int last = (p + 1) * newHeight / size;

        counts[p] = (last - first) * newWidth * CHANNELS;
        displacements[p] = first * newWidth * CHANNELS;
    }

    // 7. Measure execution time
    MPI_Barrier(MPI_COMM_WORLD);

    double startTime = MPI_Wtime();

    // 8. Each process scales its assigned rows using OpenMP
    scaleImage(
        inputImage,
        localOutput,
        width,
        height,
        newWidth,
        scaleFactor,
        startRow,
        endRow
    );

    // 9. Collect all output rows on root
    MPI_Gatherv(
        localOutput,
        localRows * newWidth * CHANNELS,
        MPI_UNSIGNED_CHAR,
        outputImage,
        counts,
        displacements,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    double endTime = MPI_Wtime();

    double localTime = endTime - startTime;
    double totalTime;

    MPI_Reduce(
        &localTime,
        &totalTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // 10. Root saves the result and prints timing
    if (rank == 0) {

        stbi_write_png(
            "output.png",
            newWidth,
            newHeight,
            CHANNELS,
            outputImage,
            newWidth * CHANNELS
        );

        printf("Original image: %d x %d\n", width, height);
        printf("Scaled image: %d x %d\n", newWidth, newHeight);
        printf("MPI processes: %d\n", size);
        printf("OpenMP threads per process: %d\n",
               omp_get_max_threads());
        printf("Execution time: %.6f seconds\n", totalTime);

        free(outputImage);
    }

    // 11. Free memory
    free(localOutput);
    free(counts);
    free(displacements);

    if (rank == 0)
        stbi_image_free(inputImage);
    else
        free(inputImage);

    MPI_Finalize();

    return EXIT_SUCCESS;
}
