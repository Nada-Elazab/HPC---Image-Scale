
// CUDA-only version of the Box-Filter Averaging downscaler.
//
// Two execution modes, selected on the command line:
//
//   ./scale_cuda basic       Global memory only, pageable host memory.
//                            The kernel is a direct port of scaleImage()
//                            from scale_seq.c: one thread per output pixel.
//
//   ./scale_cuda optimized   (default) Shared memory tiles, constant memory
//                            for the read-only parameters, 4-byte (uchar4)
//                            coalesced loads and pinned host memory.
//
// Both modes compute exactly the same box averages as scale_seq.c,
// scale_mpi.c and scale_mpi_omp.c: same block boundaries (same float
// expressions), same integer sums and the same truncating division.
// Do NOT build with --use_fast_math: approximate float division could move
// a block boundary by one pixel and change the output.

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4

// Thread block: one thread per output pixel.
// 32 threads in x = one warp per block row, so a warp works on
// 32 neighbouring output pixels of the same row.
#define BLOCK_W 32
#define BLOCK_H 8                   // 32 x 8 = 256 threads per block

// Shared-memory chunk used by the optimized kernel, in pixels.
// 8 rows x 512 pixels x 4 bytes = 16 KB per block, so 4 blocks
// (1024 threads) can be resident on one Turing SM.
#define CHUNK_W 512
#define CHUNK_H BLOCK_H             // one chunk row per warp

#define CUDA_CHECK(call)                                            \
    do {                                                            \
        cudaError_t err = (call);                                   \
        if (err != cudaSuccess) {                                   \
            printf("CUDA error %s at %s:%d\n",                      \
                   cudaGetErrorString(err), __FILE__, __LINE__);    \
            exit(EXIT_FAILURE);                                     \
        }                                                           \
    } while (0)

// Read-only parameters shared by every thread (optimized mode).
// All threads of a warp read the same address, which is the access
// pattern constant memory is built for (one broadcast per warp).
struct ScaleParams {
    int width;
    int height;
    int newWidth;
    int newHeight;
    float scaleFactor;
};

__constant__ ScaleParams c_params;

// ---------------------------------------------------------------------------
// Basic kernel: global memory only.
// Same loops as scaleImage() in scale_seq.c, with the two outer loops
// replaced by the CUDA thread index. The row-range arguments follow the
// MPI version so the same kernel can process a slice of the image.
// ---------------------------------------------------------------------------
__global__ void scaleKernelBasic(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int newWidth,
    float scaleFactor,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = outputStartRow + blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= newWidth || y >= outputEndRow)
        return;

    int startX = (int)(x / scaleFactor);
    int startY = (int)(y / scaleFactor);

    int endX = (int)((x + 1) / scaleFactor);
    int endY = (int)((y + 1) / scaleFactor);

    unsigned int sum[CHANNELS] = {0};
    int count = 0;

    for (int sy = startY; sy < endY && sy < height; sy++) {
        for (int sx = startX; sx < endX && sx < width; sx++) {

            int localY = sy - inputStartRow;

            size_t srcIndex =
                ((size_t)localY * width + sx) * CHANNELS;

            // 4 separate 1-byte loads straight from global memory
            for (int c = 0; c < CHANNELS; c++) {
                sum[c] += input[srcIndex + c];
            }

            count++;
        }
    }

    size_t dstIndex =
        ((size_t)(y - outputStartRow) * newWidth + x) * CHANNELS;

    for (int c = 0; c < CHANNELS; c++) {
        output[dstIndex + c] =
            (unsigned char)(sum[c] / count);
    }
}

// ---------------------------------------------------------------------------
// Optimized kernel: shared memory + constant memory + uchar4 accesses.
//
// The block's 32 x 8 output pixels need a footprint of input pixels
// (320 x 80 for scale 0.1, i.e. 100 KB: too big for shared memory).
// The block walks that footprint in 8 x 512-pixel chunks:
//   a) every warp copies one chunk row with coalesced 4-byte loads
//      (32 consecutive pixels = one 128-byte transaction per step),
//   b) __syncthreads(),
//   c) every thread adds the part of its own box that lies in the chunk,
//      reading from shared memory,
//   d) __syncthreads() before the chunk is overwritten.
//
// Boxes of neighbouring output pixels do not overlap (scale <= 1), so no
// halo is needed: the footprint is exactly the union of the block's boxes,
// computed with the same formulas as the box boundaries.
// ---------------------------------------------------------------------------
__global__ void scaleKernelShared(
    const uchar4* input,
    uchar4* output,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow
) {
    __shared__ uchar4 tile[CHUNK_H][CHUNK_W];

    // Parameters come from constant memory (broadcast to the warp)
    const int width = c_params.width;
    const int height = c_params.height;
    const int newWidth = c_params.newWidth;
    const float scaleFactor = c_params.scaleFactor;

    // 1. Output pixel computed by this thread
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    int x = blockIdx.x * BLOCK_W + tx;
    int y = outputStartRow + blockIdx.y * BLOCK_H + ty;

    bool active = (x < newWidth && y < outputEndRow);

    // 2. This thread's box (same expressions as scale_seq.c, clipped)
    int startX = (int)(x / scaleFactor);
    int startY = (int)(y / scaleFactor);

    int endX = min((int)((x + 1) / scaleFactor), width);
    int endY = min((int)((y + 1) / scaleFactor), height);

    // Threads outside the image still help load chunks but add nothing
    if (!active) {
        endX = startX;
        endY = startY;
    }

    // 3. Input footprint of the whole block (union of its boxes)
    int blockX0 = blockIdx.x * BLOCK_W;
    int blockX1 = min(blockX0 + BLOCK_W, newWidth);

    int blockY0 = outputStartRow + blockIdx.y * BLOCK_H;
    int blockY1 = min(blockY0 + BLOCK_H, outputEndRow);

    int footX0 = (int)(blockX0 / scaleFactor);
    int footX1 = min((int)(blockX1 / scaleFactor), width);

    int footY0 = (int)(blockY0 / scaleFactor);
    int footY1 = min((int)(blockY1 / scaleFactor), height);

    // Per-thread sums live in registers
    unsigned int sum[CHANNELS] = {0};

    // 4. Walk the footprint chunk by chunk.
    //    The loop bounds are the same for every thread of the block,
    //    so all threads reach every __syncthreads().
    for (int chunkY = footY0; chunkY < footY1; chunkY += CHUNK_H) {

        int chunkRows = min(CHUNK_H, footY1 - chunkY);

        for (int chunkX = footX0; chunkX < footX1; chunkX += CHUNK_W) {

            int chunkCols = min(CHUNK_W, footX1 - chunkX);

            // 4a. Cooperative load: warp ty copies chunk row ty,
            //     32 consecutive pixels (128 bytes) per step
            if (ty < chunkRows) {

                const uchar4* srcRow = input
                    + (size_t)(chunkY + ty - inputStartRow) * width
                    + chunkX;

                for (int c = tx; c < chunkCols; c += BLOCK_W) {
                    tile[ty][c] = srcRow[c];
                }
            }

            __syncthreads();

            // 4b. Add the part of this thread's box inside the chunk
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

            // 4c. Everyone is done with this chunk before it is reused
            __syncthreads();
        }
    }

    // 5. Average and write: one coalesced 4-byte store per thread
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

// Wall-clock time in seconds (used only for the untimed setup report)
static double wallTime() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char* argv[]) {

    int width, height, original_channels;
    float scaleFactor = 0.1f;

    // Mode: optimized (default) or basic
    int optimized = 1;

    if (argc > 1 && strcmp(argv[1], "basic") == 0)
        optimized = 0;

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

    size_t inputSize = (size_t)width * height * CHANNELS;
    size_t outputSize = (size_t)newWidth * newHeight * CHANNELS;

    // 3. One-time GPU setup (not timed, like image loading and
    //    MPI_Init in the other versions)
    double setupStart = wallTime();

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));                // creates the CUDA context

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    unsigned char* hostInput = NULL;
    unsigned char* hostOutput = NULL;

    if (optimized) {
        // Pinned (page-locked) host buffers: the GPU's DMA engine can read
        // them directly, so transfers run at full PCIe speed
        CUDA_CHECK(cudaMallocHost((void**)&hostInput, inputSize));
        CUDA_CHECK(cudaMallocHost((void**)&hostOutput, outputSize));

        memcpy(hostInput, inputImage, inputSize);
    } else {
        // Pageable host buffers: the driver copies them through an
        // internal pinned staging buffer first
        hostInput = inputImage;
        hostOutput = (unsigned char*)malloc(outputSize);

        if (hostOutput == NULL) {
            printf("Memory allocation failed!\n");
            stbi_image_free(inputImage);
            return EXIT_FAILURE;
        }
    }

    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_input, inputSize));
    CUDA_CHECK(cudaMalloc((void**)&d_output, outputSize));

    if (optimized) {
        ScaleParams params = { width, height, newWidth, newHeight, scaleFactor };
        CUDA_CHECK(cudaMemcpyToSymbol(c_params, &params, sizeof(params)));
    }

    dim3 block(BLOCK_W, BLOCK_H);
    dim3 grid(
        (newWidth + BLOCK_W - 1) / BLOCK_W,
        (newHeight + BLOCK_H - 1) / BLOCK_H
    );

    // Warm-up launch (untimed): the first launch also loads the kernel
    // code onto the GPU. Its output is overwritten by the timed run.
    if (optimized) {
        scaleKernelShared<<<grid, block>>>(
            (const uchar4*)d_input, (uchar4*)d_output,
            0, newHeight, 0
        );
    } else {
        scaleKernelBasic<<<grid, block>>>(
            d_input, d_output, width, height, newWidth,
            scaleFactor, 0, newHeight, 0
        );
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double setupTime = wallTime() - setupStart;

    // 4. Timed region: host-to-device copy, kernel, device-to-host copy
    cudaEvent_t evStart, evCopiedIn, evKernelDone, evCopiedOut;

    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evCopiedIn));
    CUDA_CHECK(cudaEventCreate(&evKernelDone));
    CUDA_CHECK(cudaEventCreate(&evCopiedOut));

    CUDA_CHECK(cudaEventRecord(evStart));

    CUDA_CHECK(cudaMemcpy(d_input, hostInput, inputSize,
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(evCopiedIn));

    if (optimized) {
        scaleKernelShared<<<grid, block>>>(
            (const uchar4*)d_input, (uchar4*)d_output,
            0, newHeight, 0
        );
    } else {
        scaleKernelBasic<<<grid, block>>>(
            d_input, d_output, width, height, newWidth,
            scaleFactor, 0, newHeight, 0
        );
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(evKernelDone));

    CUDA_CHECK(cudaMemcpy(hostOutput, d_output, outputSize,
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(evCopiedOut));
    CUDA_CHECK(cudaEventSynchronize(evCopiedOut));

    float copyInMs, kernelMs, copyOutMs, totalMs;

    CUDA_CHECK(cudaEventElapsedTime(&copyInMs, evStart, evCopiedIn));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, evCopiedIn, evKernelDone));
    CUDA_CHECK(cudaEventElapsedTime(&copyOutMs, evKernelDone, evCopiedOut));
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, evStart, evCopiedOut));

    // 5. Save output PNG
    if (!stbi_write_png(
        "output.png",
        newWidth,
        newHeight,
        CHANNELS,
        hostOutput,
        newWidth * CHANNELS
    )) {
        printf("Error saving image!\n");
    }

    // 6. Print results
    printf("Original image: %d x %d\n", width, height);
    printf("Scaled image: %d x %d\n", newWidth, newHeight);
    printf("GPU: %s\n", prop.name);
    printf("CUDA mode: %s\n", optimized ? "optimized" : "basic");
    printf("Block: %d x %d threads, grid: %d x %d blocks\n",
           BLOCK_W, BLOCK_H, grid.x, grid.y);
    printf("One-time setup (not in total): %.6f seconds\n", setupTime);
    printf("Host to device copy: %.6f seconds\n", copyInMs / 1000.0);
    printf("Computation time (kernel): %.6f seconds\n", kernelMs / 1000.0);
    printf("Device to host copy: %.6f seconds\n", copyOutMs / 1000.0);
    printf("Total GPU time: %.6f seconds\n", totalMs / 1000.0);

    // 7. Free memory
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evCopiedIn));
    CUDA_CHECK(cudaEventDestroy(evKernelDone));
    CUDA_CHECK(cudaEventDestroy(evCopiedOut));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    if (optimized) {
        CUDA_CHECK(cudaFreeHost(hostInput));
        CUDA_CHECK(cudaFreeHost(hostOutput));
    } else {
        free(hostOutput);
    }

    stbi_image_free(inputImage);

    return EXIT_SUCCESS;
}
