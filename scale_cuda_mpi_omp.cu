
// CUDA + MPI + OpenMP version of the Box-Filter Averaging downscaler.
//
// Three levels of parallelism:
//   MPI     - output rows are split between processes exactly as in
//             scale_mpi.c / scale_mpi_omp.c; each rank receives only its
//             input rows with MPI_Scatterv and returns its output rows
//             with MPI_Gatherv.
//   OpenMP  - inside a rank, each thread takes an equal band of the rank's
//             output rows and drives its own CUDA stream, so the copy of
//             one band overlaps with the kernel of another.
//   CUDA    - one GPU thread per output pixel (same optimized kernel as
//             scale_cuda.cu: shared memory + constant memory + uchar4).
//
// Ranks on the same node are spread over the node's GPUs
// (local rank % GPU count). With one GPU, all ranks share it.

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

#define BLOCK_W 32
#define BLOCK_H 8
#define CHUNK_W 512
#define CHUNK_H BLOCK_H

// exit() (not MPI_Abort) so the macro is safe inside OpenMP threads;
// mpirun stops the whole job when one process exits early.
#define CUDA_CHECK(call)                                            \
    do {                                                            \
        cudaError_t err = (call);                                   \
        if (err != cudaSuccess) {                                   \
            printf("CUDA error %s at %s:%d\n",                      \
                   cudaGetErrorString(err), __FILE__, __LINE__);    \
            exit(EXIT_FAILURE);                                     \
        }                                                           \
    } while (0)

struct ScaleParams {
    int width;
    int height;
    int newWidth;
    int newHeight;
    float scaleFactor;
};

__constant__ ScaleParams c_params;

// Same kernel as scaleKernelShared() in scale_cuda.cu
__global__ void scaleKernelShared(
    const uchar4* input,
    uchar4* output,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow
) {
    __shared__ uchar4 tile[CHUNK_H][CHUNK_W];

    const int width = c_params.width;
    const int height = c_params.height;
    const int newWidth = c_params.newWidth;
    const float scaleFactor = c_params.scaleFactor;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    int x = blockIdx.x * BLOCK_W + tx;
    int y = outputStartRow + blockIdx.y * BLOCK_H + ty;

    bool active = (x < newWidth && y < outputEndRow);

    int startX = (int)(x / scaleFactor);
    int startY = (int)(y / scaleFactor);

    int endX = min((int)((x + 1) / scaleFactor), width);
    int endY = min((int)((y + 1) / scaleFactor), height);

    if (!active) {
        endX = startX;
        endY = startY;
    }

    int blockX0 = blockIdx.x * BLOCK_W;
    int blockX1 = min(blockX0 + BLOCK_W, newWidth);

    int blockY0 = outputStartRow + blockIdx.y * BLOCK_H;
    int blockY1 = min(blockY0 + BLOCK_H, outputEndRow);

    int footX0 = (int)(blockX0 / scaleFactor);
    int footX1 = min((int)(blockX1 / scaleFactor), width);

    int footY0 = (int)(blockY0 / scaleFactor);
    int footY1 = min((int)(blockY1 / scaleFactor), height);

    unsigned int sum[CHANNELS] = {0};

    for (int chunkY = footY0; chunkY < footY1; chunkY += CHUNK_H) {

        int chunkRows = min(CHUNK_H, footY1 - chunkY);

        for (int chunkX = footX0; chunkX < footX1; chunkX += CHUNK_W) {

            int chunkCols = min(CHUNK_W, footX1 - chunkX);

            if (ty < chunkRows) {

                const uchar4* srcRow = input
                    + (size_t)(chunkY + ty - inputStartRow) * width
                    + chunkX;

                for (int c = tx; c < chunkCols; c += BLOCK_W) {
                    tile[ty][c] = srcRow[c];
                }
            }

            __syncthreads();

            int y0 = max(startY, chunkY);
            int y1 = min(endY, chunkY + chunkRows);

            int x0 = max(startX, chunkX);
            int x1 = min(endX, chunkX + chunkCols);

            for (int sy = y0; sy < y1; sy++) {
                for (int sx = x0; sx < x1; sx++) {

                    uchar4 p = tile[sy - chunkY][sx - chunkX];

                    sum[0] += p.x;
                    sum[1] += p.y;
                    sum[2] += p.z;
                    sum[3] += p.w;
                }
            }

            __syncthreads();
        }
    }

    if (active) {

        int count = (endX - startX) * (endY - startY);

        output[(size_t)(y - outputStartRow) * newWidth + x] = make_uchar4(
            (unsigned char)(sum[0] / count),
            (unsigned char)(sum[1] / count),
            (unsigned char)(sum[2] / count),
            (unsigned char)(sum[3] / count)
        );
    }
}

int main(int argc, char* argv[]) {

    // Only the master thread calls MPI; OpenMP threads only call CUDA
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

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

    // 3. Select a GPU: ranks on the same node are spread over its GPUs
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &nodeComm);

    int localRank;
    MPI_Comm_rank(nodeComm, &localRank);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {
        printf("Rank %d: no CUDA device found!\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int device = localRank % deviceCount;

    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaFree(0));                // create the context now

    // 4. Divide output rows among MPI processes (as in scale_mpi_omp.c)
    int outputStartRow = rank * newHeight / size;
    int outputEndRow = (rank + 1) * newHeight / size;

    int localOutputRows = outputEndRow - outputStartRow;

    int inputStartRow = (int)(outputStartRow / scaleFactor);
    int inputEndRow = (int)(outputEndRow / scaleFactor);

    if (inputEndRow > height)
        inputEndRow = height;

    int localInputRows = inputEndRow - inputStartRow;

    // 5. Prepare Scatterv and Gatherv information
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

    // 6. Allocate buffers.
    //    Local host buffers are pinned: Scatterv writes straight into
    //    memory the GPU can copy from asynchronously (no staging copy).
    size_t localInputSize =
        (size_t)(localInputRows > 0 ? localInputRows : 1) * width * CHANNELS;

    size_t localOutputSize =
        (size_t)(localOutputRows > 0 ? localOutputRows : 1) * newWidth * CHANNELS;

    CUDA_CHECK(cudaMallocHost((void**)&localInput, localInputSize));
    CUDA_CHECK(cudaMallocHost((void**)&localOutput, localOutputSize));

    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_input, localInputSize));
    CUDA_CHECK(cudaMalloc((void**)&d_output, localOutputSize));

    ScaleParams params = { width, height, newWidth, newHeight, scaleFactor };
    CUDA_CHECK(cudaMemcpyToSymbol(c_params, &params, sizeof(params)));

    if (rank == 0) {

        outputImage = (unsigned char*)malloc(
            (size_t)newWidth * newHeight * CHANNELS
        );

        if (!outputImage) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    // Warm-up launch (untimed) so the timed run does not include
    // loading the kernel onto the GPU
    if (localOutputRows > 0) {
        dim3 block(BLOCK_W, BLOCK_H);
        dim3 grid((newWidth + BLOCK_W - 1) / BLOCK_W,
                  (localOutputRows + BLOCK_H - 1) / BLOCK_H);

        scaleKernelShared<<<grid, block>>>(
            (const uchar4*)d_input, (uchar4*)d_output,
            outputStartRow, outputEndRow, inputStartRow
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 7. Start timing
    MPI_Barrier(MPI_COMM_WORLD);

    double totalStart = MPI_Wtime();

    // 8. Scatter only the required input rows (into pinned memory)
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

    double gpuStart = MPI_Wtime();

    // 9. OpenMP threads split this rank's rows into bands; each thread
    //    copies its band in, runs the kernel and copies it out on its own
    //    CUDA stream. Bands use disjoint input and output rows.
    double kernelMs = 0.0;

    #pragma omp parallel reduction(+:kernelMs)
    {
        int t = omp_get_thread_num();
        int nt = omp_get_num_threads();

        // The current device is per host thread in the CUDA runtime
        CUDA_CHECK(cudaSetDevice(device));

        int bandStartRow = outputStartRow + t * localOutputRows / nt;
        int bandEndRow = outputStartRow + (t + 1) * localOutputRows / nt;

        if (bandEndRow > bandStartRow) {

            int bandInputStart = (int)(bandStartRow / scaleFactor);
            int bandInputEnd = (int)(bandEndRow / scaleFactor);

            if (bandInputEnd > height)
                bandInputEnd = height;

            // Byte offsets inside this rank's local buffers
            size_t inOffset =
                (size_t)(bandInputStart - inputStartRow) * width * CHANNELS;
            size_t inBytes =
                (size_t)(bandInputEnd - bandInputStart) * width * CHANNELS;

            size_t outOffset =
                (size_t)(bandStartRow - outputStartRow) * newWidth * CHANNELS;
            size_t outBytes =
                (size_t)(bandEndRow - bandStartRow) * newWidth * CHANNELS;

            cudaStream_t stream;
            cudaEvent_t kernelStart, kernelEnd;

            CUDA_CHECK(cudaStreamCreate(&stream));
            CUDA_CHECK(cudaEventCreate(&kernelStart));
            CUDA_CHECK(cudaEventCreate(&kernelEnd));

            CUDA_CHECK(cudaMemcpyAsync(d_input + inOffset,
                                       localInput + inOffset, inBytes,
                                       cudaMemcpyHostToDevice, stream));

            dim3 block(BLOCK_W, BLOCK_H);
            dim3 grid((newWidth + BLOCK_W - 1) / BLOCK_W,
                      (bandEndRow - bandStartRow + BLOCK_H - 1) / BLOCK_H);

            CUDA_CHECK(cudaEventRecord(kernelStart, stream));

            // The kernel indexes input rows relative to the rank's buffer
            // (inputStartRow) and writes output rows relative to the band
            scaleKernelShared<<<grid, block, 0, stream>>>(
                (const uchar4*)d_input,
                (uchar4*)(d_output + outOffset),
                bandStartRow,
                bandEndRow,
                inputStartRow
            );
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaEventRecord(kernelEnd, stream));

            CUDA_CHECK(cudaMemcpyAsync(localOutput + outOffset,
                                       d_output + outOffset, outBytes,
                                       cudaMemcpyDeviceToHost, stream));

            CUDA_CHECK(cudaStreamSynchronize(stream));

            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, kernelStart, kernelEnd));
            kernelMs += ms;

            CUDA_CHECK(cudaEventDestroy(kernelStart));
            CUDA_CHECK(cudaEventDestroy(kernelEnd));
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }

    double gpuEnd = MPI_Wtime();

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
    double localKernelTime = kernelMs / 1000.0;
    double localGpuTime = gpuEnd - gpuStart;
    double localTotalTime = totalEnd - totalStart;

    double maxKernelTime, maxGpuTime, maxTotalTime;

    MPI_Reduce(&localKernelTime, &maxKernelTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(&localGpuTime, &maxGpuTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(&localTotalTime, &maxTotalTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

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
        printf("OpenMP threads (CUDA streams) per process: %d\n",
               omp_get_max_threads());
        printf("GPUs visible per node: %d\n", deviceCount);

        printf("Computation time (kernel): %.6f seconds\n", maxKernelTime);
        printf("GPU time (copies + kernel): %.6f seconds\n", maxGpuTime);
        printf("Total parallel time: %.6f seconds\n", maxTotalTime);

        free(outputImage);
    }

    // 13. Free memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    CUDA_CHECK(cudaFreeHost(localInput));
    CUDA_CHECK(cudaFreeHost(localOutput));

    free(inputCounts);
    free(inputDispls);
    free(outputCounts);
    free(outputDispls);

    if (rank == 0)
        stbi_image_free(inputImage);

    MPI_Comm_free(&nodeComm);

    MPI_Finalize();

    return EXIT_SUCCESS;
}
