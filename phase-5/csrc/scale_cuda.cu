#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>

#include "imgscale.h"

static __constant__ float d_scaleFactor;

static __global__ void scaleImage(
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

// Same steps as main() in scale_cuda.cu, without reading/writing the image.
// kernelTime = kernel only, totalTime = copy to GPU + kernel + copy back.
extern "C" int scale_cuda(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    double* kernelTime,
    double* totalTime
) {
    int newWidth = (int)(width * scaleFactor);
    int newHeight = (int)(height * scaleFactor);

    if (scaleFactor <= 0.0f || scaleFactor > 1.0f ||
        newWidth < 1 || newHeight < 1) {

        printf("Invalid scale factor or output dimensions!\n");
        return -1;
    }

    size_t inputSize =
        (size_t)width * height * CHANNELS;

    size_t outputSize =
        (size_t)newWidth * newHeight * CHANNELS;

    unsigned char *d_inputImage, *d_outputImage;

    if (cudaMalloc(&d_inputImage, inputSize) != cudaSuccess ||
        cudaMalloc(&d_outputImage, outputSize) != cudaSuccess) {

        printf("CUDA Error: %s\n", cudaGetErrorString(cudaGetLastError()));
        return -1;
    }

    cudaMemcpyToSymbol(
        d_scaleFactor,
        &scaleFactor,
        sizeof(float)
    );

    int threadsPerBlock = 256;
    int totalPixels = newWidth * newHeight;

    int blocksPerGrid =
        (totalPixels + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t totalStart, start, stop, totalStop;

    cudaEventCreate(&totalStart);
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&totalStop);

    cudaEventRecord(totalStart);

    cudaMemcpy(
        d_inputImage,
        inputImage,
        inputSize,
        cudaMemcpyHostToDevice
    );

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

    cudaError_t error = cudaGetLastError();

    cudaMemcpy(
        outputImage,
        d_outputImage,
        outputSize,
        cudaMemcpyDeviceToHost
    );

    cudaEventRecord(totalStop);
    cudaEventSynchronize(totalStop);

    float kernelMs, totalMs;

    cudaEventElapsedTime(&kernelMs, start, stop);
    cudaEventElapsedTime(&totalMs, totalStart, totalStop);

    *kernelTime = kernelMs / 1000.0;
    *totalTime = totalMs / 1000.0;

    cudaEventDestroy(totalStart);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(totalStop);

    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    if (error != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(error));
        return -1;
    }

    return 0;
}
