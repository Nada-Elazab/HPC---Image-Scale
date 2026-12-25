#include <stdlib.h>
#include <stdio.h>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "imgscale.h"

static __constant__ float d_scaleFactor;

#define CUDA_CHECK(call) do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(error)); \
        return -1; \
    } \
} while (0)


static __global__ void scaleImage(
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


// Select a GPU for this process and create its CUDA context
// (so the context creation is not inside the timed part).
extern "C" int select_gpu(int localRank) {

    int gpuCount;

    CUDA_CHECK(cudaGetDeviceCount(&gpuCount));

    if (gpuCount == 0) {
        printf("No CUDA-compatible GPU found!\n");
        return -1;
    }

    CUDA_CHECK(cudaSetDevice(localRank % gpuCount));
    CUDA_CHECK(cudaFree(0));

    return 0;
}


// The GPU part of scale_mpi_omp_cuda.cu:
// copy rows to GPU -> OpenMP threads launch kernels on their own streams -> copy back.
static int scaleOnGpu(
    const unsigned char* localInput,
    unsigned char* localOutput,
    unsigned char* d_input,
    unsigned char* d_output,
    size_t inputSize,
    size_t outputSize,
    int width,
    int height,
    int newWidth,
    int outputStartRow,
    int localOutputRows,
    int inputStartRow,
    int localInputRows
) {
    // Copy local input data to GPU global memory
    CUDA_CHECK(cudaMemcpy(
        d_input,
        localInput,
        inputSize,
        cudaMemcpyHostToDevice
    ));

    int maxThreads = omp_get_max_threads();

    cudaError_t* threadErrors =
        (cudaError_t*)malloc(maxThreads * sizeof(cudaError_t));

    if (!threadErrors)
        return -1;

    for (int t = 0; t < maxThreads; t++)
        threadErrors[t] = cudaSuccess;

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
        }

        for (int t = 0; t < maxThreads; t++) {
            if (threadErrors[t] != cudaSuccess) {
                printf("CUDA Error: %s\n",
                       cudaGetErrorString(threadErrors[t]));

                free(threadErrors);
                return -1;
            }
        }
    }

    free(threadErrors);

    // Copy result from GPU to CPU
    CUDA_CHECK(cudaMemcpy(
        localOutput,
        d_output,
        outputSize,
        cudaMemcpyDeviceToHost
    ));

    return 0;
}


// Scales rows [outputStartRow, outputEndRow) on the GPU.
// Used by the Python MPI version. Call select_gpu() first.
extern "C" int scale_rows_cuda_omp(
    const unsigned char* localInput,
    unsigned char* localOutput,
    int width,
    int height,
    float scaleFactor,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow,
    int localInputRows,
    int numThreads,
    double* gpuTime
) {
    int newWidth = (int)(width * scaleFactor);
    int localOutputRows = outputEndRow - outputStartRow;

    if (numThreads > 0)
        omp_set_num_threads(numThreads);

    size_t inputSize =
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS;

    size_t outputSize =
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS;

    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;

    CUDA_CHECK(cudaMalloc(&d_input, inputSize));
    CUDA_CHECK(cudaMalloc(&d_output, outputSize));

    CUDA_CHECK(cudaMemcpyToSymbol(
        d_scaleFactor,
        &scaleFactor,
        sizeof(float)
    ));

    double computeStart = MPI_Wtime();

    int result = scaleOnGpu(
        localInput,
        localOutput,
        d_input,
        d_output,
        inputSize,
        outputSize,
        width,
        height,
        newWidth,
        outputStartRow,
        localOutputRows,
        inputStartRow,
        localInputRows
    );

    *gpuTime = MPI_Wtime() - computeStart;

    cudaFree(d_input);
    cudaFree(d_output);

    return result;
}


// Same steps as main() in scale_mpi_omp_cuda.cu, without reading/writing the image.
// inputImage and outputImage are only used on rank 0.
extern "C" int scale_mpi_omp_cuda(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int numThreads,
    int commHandle,
    double* gpuTime,
    double* totalTime
) {
    // The communicator comes from mpi4py (comm.py2f())
    MPI_Comm comm = MPI_Comm_f2c(commHandle);

    int rank, size;

    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (numThreads > 0)
        omp_set_num_threads(numThreads);

    // Select a GPU for each MPI process
    MPI_Comm localComm;
    int localRank;

    MPI_Comm_split_type(
        comm,
        MPI_COMM_TYPE_SHARED,
        rank,
        MPI_INFO_NULL,
        &localComm
    );

    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_free(&localComm);

    if (select_gpu(localRank) != 0)
        MPI_Abort(comm, EXIT_FAILURE);

    // Broadcast image dimensions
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


    // Allocate local buffers
    unsigned char* localInput = (unsigned char*)malloc(
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS
    );

    unsigned char* localOutput = (unsigned char*)malloc(
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS
    );

    if (!localInput || !localOutput) {
        MPI_Abort(comm, EXIT_FAILURE);
    }


    // Allocate GPU memory
    size_t inputSize =
        (size_t)(localInputRows > 0 ? localInputRows : 1)
        * width * CHANNELS;

    size_t outputSize =
        (size_t)(localOutputRows > 0 ? localOutputRows : 1)
        * newWidth * CHANNELS;

    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;

    if (cudaMalloc(&d_input, inputSize) != cudaSuccess ||
        cudaMalloc(&d_output, outputSize) != cudaSuccess ||
        cudaMemcpyToSymbol(d_scaleFactor, &scaleFactor, sizeof(float)) != cudaSuccess) {

        printf("CUDA Error: %s\n", cudaGetErrorString(cudaGetLastError()));
        MPI_Abort(comm, EXIT_FAILURE);
    }


    // Start timing
    MPI_Barrier(comm);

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
        comm
    );


    double computeStart = MPI_Wtime();

    if (scaleOnGpu(
            localInput,
            localOutput,
            d_input,
            d_output,
            inputSize,
            outputSize,
            width,
            height,
            newWidth,
            outputStartRow,
            localOutputRows,
            inputStartRow,
            localInputRows) != 0) {

        MPI_Abort(comm, EXIT_FAILURE);
    }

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
        comm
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
        *gpuTime = maxComputeTime;
        *totalTime = maxTotalTime;
    }
    else {
        *gpuTime = localComputeTime;
        *totalTime = localTotalTime;
    }


    // Free GPU memory
    cudaFree(d_input);
    cudaFree(d_output);

    // Free CPU memory
    free(localInput);
    free(localOutput);

    free(inputCounts);
    free(inputDispls);
    free(outputCounts);
    free(outputDispls);

    return 0;
}
