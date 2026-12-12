
#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4
#define BLOCK_SIZE 8

__constant__ float d_scaleFactor;

__global__ void scaleImage(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    int newWidth,
    int newHeight,
    int maxTileWidth,
    int maxTileHeight
) {
    extern __shared__ unsigned char sharedImage[];

    int x0 = blockIdx.x * BLOCK_SIZE;
    int y0 = blockIdx.y * BLOCK_SIZE;

    int x = x0 + threadIdx.x;
    int y = y0 + threadIdx.y;

    int blockWidth = min(BLOCK_SIZE, newWidth - x0);
    int blockHeight = min(BLOCK_SIZE, newHeight - y0);

    int tileStartX = (int)(x0 / d_scaleFactor);
    int tileStartY = (int)(y0 / d_scaleFactor);

    int tileEndX = (int)((x0 + blockWidth) / d_scaleFactor);
    int tileEndY = (int)((y0 + blockHeight) / d_scaleFactor);

    if (tileEndX > width)
        tileEndX = width;

    if (tileEndY > height)
        tileEndY = height;

    int tileWidth = tileEndX - tileStartX;
    int tileHeight = tileEndY - tileStartY;

    int tileSize = tileWidth * tileHeight * CHANNELS;

    int threadId = threadIdx.y * blockDim.x + threadIdx.x;
    int totalThreads = blockDim.x * blockDim.y;

    for (int i = threadId; i < tileSize; i += totalThreads) {

        int localPixel = i / CHANNELS;
        int channel = i % CHANNELS;

        int localX = localPixel % tileWidth;
        int localY = localPixel / tileWidth;

        int srcIndex =
            ((tileStartY + localY) * width + tileStartX + localX)
            * CHANNELS + channel;

        sharedImage[i] = inputImage[srcIndex];
    }

    __syncthreads();

    if (x < newWidth && y < newHeight) {

        int startX = (int)(x / d_scaleFactor);
        int startY = (int)(y / d_scaleFactor);

        int endX = (int)((x + 1) / d_scaleFactor);
        int endY = (int)((y + 1) / d_scaleFactor);

        unsigned int sum[CHANNELS] = {0};
        int count = 0;

        for (int sy = startY; sy < endY && sy < height; sy++) {
            for (int sx = startX; sx < endX && sx < width; sx++) {

                int localX = sx - tileStartX;
                int localY = sy - tileStartY;

                int srcIndex =
                    (localY * tileWidth + localX) * CHANNELS;

                for (int c = 0; c < CHANNELS; c++) {
                    sum[c] += sharedImage[srcIndex + c];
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

int main() {

    int width, height, original_channels;
    float scaleFactor = 0.1f;

    unsigned char* inputImage = stbi_load(
        "input.png",
        &width,
        &height,
        &original_channels,
        CHANNELS
    );

    if (inputImage == NULL) {
        printf("Image loading failed: %s\n", stbi_failure_reason());
        return -1;
    }

    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        printf("Invalid scale factor or output dimensions!\n");
        stbi_image_free(inputImage);
        return -1;
    }

    size_t inputSize =
        (size_t)width * height * CHANNELS;

    size_t outputSize =
        (size_t)newWidth * newHeight * CHANNELS;

    unsigned char* outputImage = (unsigned char *)malloc(outputSize);

    if (outputImage == NULL) {
        printf("Memory allocation failed!\n");
        stbi_image_free(inputImage);
        return -1;
    }

    unsigned char *d_inputImage, *d_outputImage;

    cudaMalloc(&d_inputImage, inputSize);
    cudaMalloc(&d_outputImage, outputSize);

    cudaMemcpyToSymbol(
        d_scaleFactor,
        &scaleFactor,
        sizeof(float)
    );

    int threadsPerBlock = BLOCK_SIZE;

    int blocksX = (newWidth + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocksY = (newHeight + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocks(blocksX, blocksY);

    int maxTileWidth = (int)(BLOCK_SIZE / scaleFactor) + 2;
    int maxTileHeight = (int)(BLOCK_SIZE / scaleFactor) + 2;

    size_t sharedSize =
        (size_t)maxTileWidth * maxTileHeight * CHANNELS;

    cudaMemcpy(
        d_inputImage,
        inputImage,
        inputSize,
        cudaMemcpyHostToDevice
    );

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    scaleImage<<<blocks, threads, sharedSize>>>(
        d_inputImage,
        d_outputImage,
        width,
        height,
        newWidth,
        newHeight,
        maxTileWidth,
        maxTileHeight
    );

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float executionTime;

    cudaEventElapsedTime(&executionTime, start, stop);

    cudaMemcpy(
        outputImage,
        d_outputImage,
        outputSize,
        cudaMemcpyDeviceToHost
    );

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

    printf("Original image: %d x %d\n", width, height);
    printf("Scaled image: %d x %d\n", newWidth, newHeight);
    printf("Execution time: %.6f seconds\n", executionTime / 1000.0);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    stbi_image_free(inputImage);
    free(outputImage);

    return 0;
}
