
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
    const unsigned char* localInput,
    unsigned char* localOutput,
    int width,
    int height,
    int newWidth,
    float scaleFactor,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow
) {
    // OpenMP: distribute output rows among threads
    #pragma omp parallel for schedule(static)
    for (int y = outputStartRow; y < outputEndRow; y++) {

        for (int x = 0; x < newWidth; x++) {

            int startX = (int)(x / scaleFactor);
            int startY = (int)(y / scaleFactor);

            int endX = (int)((x + 1) / scaleFactor);
            int endY = (int)((y + 1) / scaleFactor);

            unsigned int sum[CHANNELS] = {0};
            int count = 0;

            for (int sy = startY; sy < endY && sy < height; sy++) {
                for (int sx = startX; sx < endX && sx < width; sx++) {

                    // Convert global source row to local source row
                    int localY = sy - inputStartRow;

                    int srcIndex =
                        (localY * width + sx) * CHANNELS;

                    for (int c = 0; c < CHANNELS; c++) {
                        sum[c] += localInput[srcIndex + c];
                    }

                    count++;
                }
            }

            int dstIndex =
                ((y - outputStartRow) * newWidth + x) * CHANNELS;

            for (int c = 0; c < CHANNELS; c++) {
                localOutput[dstIndex + c] =
                    (unsigned char)(sum[c] / count);
            }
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

    unsigned char* localInput = NULL;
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

    newWidth = (int)(width * scaleFactor);
    newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        if (rank == 0) {
            printf("Invalid scale factor or output dimensions!\n");
            stbi_image_free(inputImage);
        }

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // 3. Divide output rows among MPI processes
    int outputStartRow = rank * newHeight / size;
    int outputEndRow = (rank + 1) * newHeight / size;

    int localOutputRows = outputEndRow - outputStartRow;

    // 4. Calculate required input rows for each process
    int inputStartRow = (int)(outputStartRow / scaleFactor);
    int inputEndRow = (int)(outputEndRow / scaleFactor);

    if (inputEndRow > height)
        inputEndRow = height;

    int localInputRows = inputEndRow - inputStartRow;

    // 5. Prepare Scatterv and Gatherv information
    int* inputCounts = malloc(size * sizeof(int));
    int* inputDispls = malloc(size * sizeof(int));

    int* outputCounts = malloc(size * sizeof(int));
    int* outputDispls = malloc(size * sizeof(int));

    if (!inputCounts || !inputDispls ||
        !outputCounts || !outputDispls) {

        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (int p = 0; p < size; p++) {

        int firstOutputRow = p * newHeight / size;
        int lastOutputRow = (p + 1) * newHeight / size;

        int firstInputRow = (int)(firstOutputRow / scaleFactor);
        int lastInputRow = (int)(lastOutputRow / scaleFactor);

        if (lastInputRow > height)
            lastInputRow = height;

        inputCounts[p] =
            (lastInputRow - firstInputRow) * width * CHANNELS;

        inputDispls[p] =
            firstInputRow * width * CHANNELS;

        outputCounts[p] =
            (lastOutputRow - firstOutputRow) * newWidth * CHANNELS;

        outputDispls[p] =
            firstOutputRow * newWidth * CHANNELS;
    }

    // 6. Allocate local buffers
    localInput = malloc(
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS
    );

    localOutput = malloc(
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS
    );

    if (!localInput || !localOutput) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // Root allocates complete output image
    if (rank == 0) {

        outputImage = malloc(
            (size_t)newWidth * newHeight * CHANNELS
        );

        if (!outputImage) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    // 7. Start timing
    MPI_Barrier(MPI_COMM_WORLD);

    double totalStart = MPI_Wtime();

    // 8. Scatter only the required input rows
    MPI_Scatterv(
        inputImage,
        inputCounts,
        inputDispls,
        MPI_UNSIGNED_CHAR,
        localInput,
        localInputRows * width * CHANNELS,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    double computeStart = MPI_Wtime();

    // 9. Scale assigned output rows using OpenMP
    scaleImage(
        localInput,
        localOutput,
        width,
        height,
        newWidth,
        scaleFactor,
        outputStartRow,
        outputEndRow,
        inputStartRow
    );

    double computeEnd = MPI_Wtime();

    // 10. Gather output rows
    MPI_Gatherv(
        localOutput,
        localOutputRows * newWidth * CHANNELS,
        MPI_UNSIGNED_CHAR,
        outputImage,
        outputCounts,
        outputDispls,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    double totalEnd = MPI_Wtime();

    // 11. Get maximum execution times
    double localComputeTime = computeEnd - computeStart;
    double localTotalTime = totalEnd - totalStart;

    double maxComputeTime, maxTotalTime;

    MPI_Reduce(
        &localComputeTime,
        &maxComputeTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    MPI_Reduce(
        &localTotalTime,
        &maxTotalTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // 12. Root saves output and prints results
    if (rank == 0) {

        if (!stbi_write_png(
            "output.png",
            newWidth,
            newHeight,
            CHANNELS,
            outputImage,
            newWidth * CHANNELS
        )) {
            printf("Error saving image!\n");
        }

        printf("\nOriginal image: %d x %d\n", width, height);
        printf("Scaled image: %d x %d\n", newWidth, newHeight);

        printf("MPI processes: %d\n", size);
        printf("OpenMP threads per process: %d\n",
               omp_get_max_threads());

        printf("Computation time: %.6f seconds\n", maxComputeTime);
        printf("Total parallel time: %.6f seconds\n", maxTotalTime);

        free(outputImage);
    }

    // 13. Free memory
    free(localInput);
    free(localOutput);

    free(inputCounts);
    free(inputDispls);
    free(outputCounts);
    free(outputDispls);

    if (rank == 0)
        stbi_image_free(inputImage);

    MPI_Finalize();

    return EXIT_SUCCESS;
}
