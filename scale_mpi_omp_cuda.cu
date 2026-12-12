
#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4

__constant__ float d_scaleFactor;

#define CUDA_CHECK(call) do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(error)); \
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); \
    } \
} while (0)


__global__ void scaleImage(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    int newWidth,
    int localInputRows,
    int inputStartRow,
    int chunkStartRow,
    int chunkRows
) {
    int pixelIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (pixelIndex >= newWidth * chunkRows)
        return;

    int x = pixelIndex % newWidth;
    int localOutputY = pixelIndex / newWidth;

    int y = chunkStartRow + localOutputY;

    int startX = (int)(x / d_scaleFactor);
    int startY = (int)(y / d_scaleFactor);

    int endX = (int)((x + 1) / d_scaleFactor);
    int endY = (int)((y + 1) / d_scaleFactor);

    unsigned int sum[CHANNELS] = {0};
    int count = 0;

    for (int sy = startY; sy < endY && sy < height; sy++) {

        int localY = sy - inputStartRow;

        if (localY < 0 || localY >= localInputRows)
            continue;

        for (int sx = startX; sx < endX && sx < width; sx++) {

            int srcIndex =
                (localY * width + sx) * CHANNELS;

            for (int c = 0; c < CHANNELS; c++) {
                sum[c] += inputImage[srcIndex + c];
            }

            count++;
        }
    }

    int dstIndex =
        (localOutputY * newWidth + x) * CHANNELS;

    if (count > 0) {
        for (int c = 0; c < CHANNELS; c++) {
            outputImage[dstIndex + c] =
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

    unsigned char* localInput = NULL;
    unsigned char* localOutput = NULL;

    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;

    // Select a GPU for each MPI process
    MPI_Comm localComm;
    int localRank, gpuCount;

    MPI_Comm_split_type(
        MPI_COMM_WORLD,
        MPI_COMM_TYPE_SHARED,
        rank,
        MPI_INFO_NULL,
        &localComm
    );

    MPI_Comm_rank(localComm, &localRank);

    CUDA_CHECK(cudaGetDeviceCount(&gpuCount));

    if (gpuCount == 0) {
        if (rank == 0)
            printf("No CUDA-compatible GPU found!\n");

        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    CUDA_CHECK(cudaSetDevice(localRank % gpuCount));

    MPI_Comm_free(&localComm);


    // Root process reads the image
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
        return -1;
    }

    // Broadcast image dimensions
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
        return -1;
    }


    // Divide output rows among MPI processes
    int outputStartRow = rank * newHeight / size;
    int outputEndRow = (rank + 1) * newHeight / size;

    int localOutputRows = outputEndRow - outputStartRow;


    // Calculate required input rows for each process
    int inputStartRow = (int)(outputStartRow / scaleFactor);
    int inputEndRow = (int)(outputEndRow / scaleFactor);

    if (inputEndRow > height)
        inputEndRow = height;

    int localInputRows = inputEndRow - inputStartRow;


    // Prepare Scatterv and Gatherv
    int* inputCounts = (int*)malloc(size * sizeof(int));
    int* inputDispls = (int*)malloc(size * sizeof(int));

    int* outputCounts = (int*)malloc(size * sizeof(int));
    int* outputDispls = (int*)malloc(size * sizeof(int));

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


    // Allocate local buffers
    localInput = (unsigned char*)malloc(
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS
    );

    localOutput = (unsigned char*)malloc(
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS
    );

    if (!localInput || !localOutput) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }


    // Root allocates complete output image
    if (rank == 0) {

        outputImage = (unsigned char*)malloc(
            (size_t)newWidth * newHeight * CHANNELS
        );

        if (!outputImage) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }


    // Allocate GPU memory
    size_t inputSize =
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS;

    size_t outputSize =
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS;

    CUDA_CHECK(cudaMalloc(&d_input, inputSize));
    CUDA_CHECK(cudaMalloc(&d_output, outputSize));

    CUDA_CHECK(cudaMemcpyToSymbol(
        d_scaleFactor,
        &scaleFactor,
        sizeof(float)
    ));


    int maxThreads = omp_get_max_threads();

    cudaError_t* threadErrors =
        (cudaError_t*)malloc(maxThreads * sizeof(cudaError_t));

    if (!threadErrors) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }


    // Start timing
    MPI_Barrier(MPI_COMM_WORLD);

    double totalStart = MPI_Wtime();


    // Scatter only the required input rows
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


    // Copy local input data to GPU global memory
    CUDA_CHECK(cudaMemcpy(
        d_input,
        localInput,
        inputSize,
        cudaMemcpyHostToDevice
    ));


    // OpenMP threads launch CUDA kernels for different output rows
    if (localOutputRows > 0) {

        #pragma omp parallel num_threads(maxThreads)
        {
            int tid = omp_get_thread_num();
            int threadCount = omp_get_num_threads();

            int firstLocalRow =
                tid * localOutputRows / threadCount;

            int lastLocalRow =
                (tid + 1) * localOutputRows / threadCount;

            int chunkRows = lastLocalRow - firstLocalRow;

            if (chunkRows > 0) {

                int chunkStartRow =
                    outputStartRow + firstLocalRow;

                unsigned char* chunkOutput =
                    d_output +
                    (size_t)firstLocalRow * newWidth * CHANNELS;

                cudaStream_t stream;

                threadErrors[tid] = cudaStreamCreate(&stream);

                if (threadErrors[tid] == cudaSuccess) {

                    int totalPixels = newWidth * chunkRows;

                    int threadsPerBlock = 256;

                    int blocksPerGrid =
                        (totalPixels + threadsPerBlock - 1)
                        / threadsPerBlock;

                    scaleImage<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
                        d_input,
                        chunkOutput,
                        width,
                        height,
                        newWidth,
                        localInputRows,
                        inputStartRow,
                        chunkStartRow,
                        chunkRows
                    );

                    threadErrors[tid] = cudaGetLastError();

                    if (threadErrors[tid] == cudaSuccess) {
                        threadErrors[tid] =
                            cudaStreamSynchronize(stream);
                    }

                    cudaError_t destroyError =
                        cudaStreamDestroy(stream);

                    if (threadErrors[tid] == cudaSuccess)
                        threadErrors[tid] = destroyError;
                }
            }
            else {
                threadErrors[tid] = cudaSuccess;
            }
        }

        for (int t = 0; t < maxThreads; t++) {
            if (threadErrors[t] != cudaSuccess) {
                printf("CUDA Error: %s\n",
                       cudaGetErrorString(threadErrors[t]));

                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }
        }
    }


    // Copy result from GPU to CPU
    CUDA_CHECK(cudaMemcpy(
        localOutput,
        d_output,
        outputSize,
        cudaMemcpyDeviceToHost
    ));

    double computeEnd = MPI_Wtime();


    // Gather output rows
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


    // Get maximum execution times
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


    // Root saves output and prints results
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

        printf("GPU processing time (H2D + kernels + D2H): %.6f seconds\n",
               maxComputeTime);

        printf("Total parallel time: %.6f seconds\n",
               maxTotalTime);

        free(outputImage);
    }


    // Free GPU memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    // Free CPU memory
    free(localInput);
    free(localOutput);

    free(inputCounts);
    free(inputDispls);
    free(outputCounts);
    free(outputDispls);

    free(threadErrors);

    if (rank == 0)
        stbi_image_free(inputImage);

    MPI_Finalize();

    return 0;
}
