#ifndef IMGSCALE_H
#define IMGSCALE_H

#ifdef __cplusplus
extern "C" {
#endif

#define CHANNELS 4

// All functions return 0 on success and -1 on failure.
// Images are RGBA (4 bytes per pixel).
// Times are returned in seconds.

// scale_seq.c
int scale_seq(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    double* executionTime
);

// scale_mpi.c
int scale_rows(
    const unsigned char* localInput,
    unsigned char* localOutput,
    int width,
    int height,
    float scaleFactor,
    int outputStartRow,
    int outputEndRow,
    int inputStartRow,
    double* computeTime
);

int scale_mpi(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int commHandle,
    double* computeTime,
    double* totalTime
);

// scale_mpi_omp.c
int scale_omp(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int numThreads,
    double* executionTime
);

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
);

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
);

// scale_cuda.cu
int scale_cuda(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    double* kernelTime,
    double* totalTime
);

// scale_cuda_sharedmem.cu
int scale_cuda_shared(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    double* kernelTime,
    double* totalTime
);

// scale_mpi_omp_cuda.cu
int select_gpu(int localRank);

int scale_rows_cuda_omp(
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
);

int scale_mpi_omp_cuda(
    const unsigned char* inputImage,
    unsigned char* outputImage,
    int width,
    int height,
    float scaleFactor,
    int numThreads,
    int commHandle,
    double* gpuTime,
    double* totalTime
);

#ifdef __cplusplus
}
#endif

#endif
