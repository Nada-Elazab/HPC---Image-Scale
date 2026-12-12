
#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 4

__constant__ float d_scaleFactor;

__global__ void scaleImage(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    int newWidth,
    int newHeight
) {
    int pixelIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (pixelIndex >= newWidth * newHeight)
        return;

    int x = pixelIndex % newWidth;
    int y = pixelIndex / newWidth;

    int startX = (int)(x / d_scaleFactor);
    int startY = (int)(y / d_scaleFactor);

    int endX = (int)((x + 1) / d_scaleFactor);
    int endY = (int)((y + 1) / d_scaleFactor);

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

    int dstIndex = pixelIndex * CHANNELS;

    for (int c = 0; c < CHANNELS; c++) {
        outputImage[dstIndex + c] =
            (unsigned char)(sum[c] / count);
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

    int threadsPerBlock = 256;
    int totalPixels = newWidth * newHeight;

    int blocksPerGrid =
        (totalPixels + threadsPerBlock - 1) / threadsPerBlock;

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

    scaleImage<<<blocksPerGrid, threadsPerBlock>>>(
        d_inputImage,
        d_outputImage,
        width,
        height,
        newWidth,
        newHeight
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
