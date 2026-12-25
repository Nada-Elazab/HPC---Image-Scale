#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>
#include <omp.h>

#include "imgscale.h"

static void scaleImage(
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

// OpenMP only, on the whole image (one process).
int scale_omp(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int numThreads,
    double* executionTime
) {
    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        printf("Invalid scale factor or output dimensions!\n");
        return -1;
    }

    if (numThreads > 0)
        omp_set_num_threads(numThreads);

    double start = omp_get_wtime();

    // The whole image is one block of rows starting at row 0
    scaleImage(
        inputImage,
        outputImage,
        width,
        height,
        newWidth,
        scaleFactor,
        0,
        newHeight,
        0
    );

    *executionTime = omp_get_wtime() - start;

    return 0;
}

// Scales only rows [outputStartRow, outputEndRow) with OpenMP threads.
// Used by the Python MPI version.
int scale_rows_omp(
    const unsigned char* localInput,
    unsigned char* localOutput,
    int width,
    int height,
    float scaleFactor,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow,
    int numThreads,
    double* computeTime
) {
    int newWidth = (int)(width * scaleFactor);

    if (numThreads > 0)
        omp_set_num_threads(numThreads);

    double computeStart = MPI_Wtime();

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

    *computeTime = MPI_Wtime() - computeStart;

    return 0;
}

// Same steps as main() in scale_mpi_omp.c, without reading/writing the image.
// inputImage and outputImage are only used on rank 0.
int scale_mpi_omp(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int numThreads,
    int commHandle,
    double* computeTime,
    double* totalTime
) {
    // The communicator comes from mpi4py (comm.py2f())
    MPI_Comm comm = MPI_Comm_f2c(commHandle);

    int rank, size;

    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (numThreads > 0)
        omp_set_num_threads(numThreads);

    // 1. Broadcast image dimensions
    MPI_Bcast(&width, 1, MPI_INT, 0, comm);
    MPI_Bcast(&height, 1, MPI_INT, 0, comm);
    MPI_Bcast(&scaleFactor, 1, MPI_FLOAT, 0, comm);

    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        if (rank == 0)
            printf("Invalid scale factor or output dimensions!\n");

        return -1;
    }

    // 2. Divide output rows among MPI processes
    int outputStartRow = rank * newHeight / size;
    int outputEndRow = (rank + 1) * newHeight / size;

    int localOutputRows = outputEndRow - outputStartRow;

    // 3. Calculate required input rows for each process
    int inputStartRow = (int)(outputStartRow / scaleFactor);
    int inputEndRow = (int)(outputEndRow / scaleFactor);

    if (inputEndRow > height)
        inputEndRow = height;

    int localInputRows = inputEndRow - inputStartRow;

    // 4. Prepare Scatterv and Gatherv information
    int* inputCounts = malloc(size * sizeof(int));
    int* inputDispls = malloc(size * sizeof(int));

    int* outputCounts = malloc(size * sizeof(int));
    int* outputDispls = malloc(size * sizeof(int));

    if (!inputCounts || !inputDispls ||
        !outputCounts || !outputDispls) {

        MPI_Abort(comm, EXIT_FAILURE);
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

    // 5. Allocate local buffers
    unsigned char* localInput = malloc(
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS
    );

    unsigned char* localOutput = malloc(
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS
    );

    if (!localInput || !localOutput) {
        MPI_Abort(comm, EXIT_FAILURE);
    }

    // 6. Start timing
    MPI_Barrier(comm);

    double totalStart = MPI_Wtime();

    // 7. Scatter only the required input rows
    MPI_Scatterv(
        inputImage,
        inputCounts,
        inputDispls,
        MPI_UNSIGNED_CHAR,
        localInput,
        localInputRows * width * CHANNELS,
        MPI_UNSIGNED_CHAR,
        0,
        comm
    );

    double computeStart = MPI_Wtime();

    // 8. Scale assigned output rows using OpenMP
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

    // 9. Gather output rows
    MPI_Gatherv(
        localOutput,
        localOutputRows * newWidth * CHANNELS,
        MPI_UNSIGNED_CHAR,
        outputImage,
        outputCounts,
        outputDispls,
        MPI_UNSIGNED_CHAR,
        0,
        comm
    );

    double totalEnd = MPI_Wtime();

    // 10. Get maximum execution times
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
        comm
    );

    MPI_Reduce(
        &localTotalTime,
        &maxTotalTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        comm
    );

    if (rank == 0) {
        *computeTime = maxComputeTime;
        *totalTime = maxTotalTime;
    }
    else {
        *computeTime = localComputeTime;
        *totalTime = localTotalTime;
    }

    // 11. Free memory
    free(localInput);
    free(localOutput);

    free(inputCounts);
    free(inputDispls);
    free(outputCounts);
    free(outputDispls);

    return 0;
}
