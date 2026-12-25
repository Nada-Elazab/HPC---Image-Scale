# Builds build/libimgscale.so
#
#   make           all versions (needs mpicc and nvcc)
#   make CUDA=0    without the CUDA versions (no GPU)
#   make clean

CUDA ?= 1
CUDA_HOME ?= /usr/local/cuda

CC = mpicc
NVCC = nvcc

CFLAGS = -O2 -fPIC -fopenmp
NVCCFLAGS = -O2 -Xcompiler -fPIC,-fopenmp $(shell mpicc --showme:compile)
LIBS = -lm

OBJS = build/scale_seq.o build/scale_mpi.o build/scale_mpi_omp.o

ifeq ($(CUDA),1)
OBJS += build/scale_cuda.o build/scale_cuda_sharedmem.o build/scale_mpi_omp_cuda.o
LIBS += -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lstdc++
endif

all: build/libimgscale.so

build:
	mkdir -p build

build/%.o: csrc/%.c csrc/imgscale.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/%.o: csrc/%.cu csrc/imgscale.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/libimgscale.so: $(OBJS)
	$(CC) -shared -fopenmp $(OBJS) -o $@ $(LIBS)

clean:
	rm -rf build

.PHONY: all clean
