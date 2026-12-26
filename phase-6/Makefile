# Builds the versions whose compilers are installed.
#   make            build into build/
#   make test       build and test
#   make sanitize   test scale_seq with AddressSanitizer and UBSan
#   make emulate    test the CUDA logic on the CPU, for machines without a GPU
#   make bench      measure the phase 5 comparison: ../input.png, factor 10
#   make bench-full measure more sizes and factors (takes much longer)
CC      ?= gcc
CXX     ?= g++
MPICC   ?= mpicc
MPICXX  ?= mpicxx
NVCC    ?= nvcc
PYTHON  ?= python3
MPIRUN  ?= mpirun --oversubscribe --bind-to none -np

# -O2 is what phase 5 used, which keeps the comparison fair.
CFLAGS     ?= -O2
NVCCFLAGS  ?= -O2
ALL_CFLAGS := $(CFLAGS) -std=c11 -Wall -Wextra -Iinclude

HAVE_MPI  := $(shell command -v $(MPICC) 2>/dev/null)
HAVE_CUDA := $(shell command -v $(NVCC) 2>/dev/null)
ifneq ($(HAVE_CUDA),)
CUDA_HOME ?= $(shell dirname "$$(dirname "$$(readlink -f "$(HAVE_CUDA)")")")
endif

B       := build
E       := build-emulated
HEADERS := $(wildcard include/*.h) third_party/stb_image.h third_party/stb_image_write.h
COMMON  := $(B)/app.o $(B)/image_io.o $(B)/partition.o

PROGRAMS := $(B)/scale_seq
ifneq ($(HAVE_MPI),)
PROGRAMS += $(B)/scale_mpi $(B)/scale_mpi_omp
else
$(info note: $(MPICC) not found, skipping the MPI versions)
endif
ifneq ($(HAVE_CUDA),)
PROGRAMS += $(B)/scale_cuda $(B)/scale_cuda_sharedmem
ifneq ($(HAVE_MPI),)
PROGRAMS += $(B)/scale_mpi_omp_cuda
endif
else
$(info note: $(NVCC) not found, skipping the CUDA versions)
endif

.PHONY: all test sanitize emulate bench bench-full clean
all: $(PROGRAMS)

$(B) $(E):
	mkdir -p $@

$(B)/mpi_app.o $(B)/scale_mpi.o: $(B)/%.o: src/%.c $(HEADERS) | $(B)
	$(MPICC) $(ALL_CFLAGS) -c $< -o $@
$(B)/scale_mpi_omp.o: src/scale_mpi_omp.c $(HEADERS) | $(B)
	$(MPICC) $(ALL_CFLAGS) -fopenmp -c $< -o $@
$(B)/%.o: src/%.c $(HEADERS) | $(B)
	$(CC) $(ALL_CFLAGS) -c $< -o $@
$(B)/%.cu.o: src/%.cu $(HEADERS) | $(B)
	$(NVCC) $(NVCCFLAGS) -Iinclude -Xcompiler -fopenmp -c $< -o $@

$(B)/scale_seq: $(B)/scale_seq.o $(COMMON)
	$(CC) $^ -o $@ -lm
$(B)/scale_mpi: $(B)/scale_mpi.o $(B)/mpi_app.o $(COMMON)
	$(MPICC) $^ -o $@ -lm
$(B)/scale_mpi_omp: $(B)/scale_mpi_omp.o $(B)/mpi_app.o $(COMMON)
	$(MPICC) -fopenmp $^ -o $@ -lm
$(B)/scale_cuda $(B)/scale_cuda_sharedmem: $(B)/%: $(B)/%.cu.o $(B)/gpu_run.cu.o $(COMMON)
	$(NVCC) $^ -o $@ -lm
$(B)/scale_mpi_omp_cuda: $(B)/scale_mpi_omp_cuda.cu.o $(B)/gpu_run.cu.o $(B)/mpi_app.o $(COMMON)
	$(MPICXX) -fopenmp $^ -o $@ -L"$(CUDA_HOME)/lib64" -lcudart_static -ldl -lrt -lpthread -lm

test: all
	$(PYTHON) tests/run_tests.py --bin $(B) --mpi "$(MPIRUN)"

sanitize:
	mkdir -p build-sanitize
	$(CC) -g -O1 -std=c11 -Wall -Wextra -Iinclude -fsanitize=address,undefined \
	    -fno-sanitize-recover=all src/scale_seq.c src/app.c src/image_io.c \
	    src/partition.c -o build-sanitize/scale_seq -lm
	$(PYTHON) tests/run_tests.py --bin build-sanitize --only scale_seq

# Needs a C++20 compiler (g++ 11 or newer) and MPI.
emulate: $(COMMON) $(B)/mpi_app.o | $(E)
	$(PYTHON) tests/cuda_emulation/build.py $(E)/src
	for name in scale_cuda scale_cuda_sharedmem; do \
	    $(CXX) -O2 -std=c++20 -pthread -I$(E)/src -Itests/cuda_emulation -Iinclude \
	        $(E)/src/$$name.cpp $(E)/src/gpu_run.cpp $(COMMON) -o $(E)/$$name -lm || exit 1; \
	done
	$(MPICXX) -O2 -std=c++20 -pthread -fopenmp -I$(E)/src -Itests/cuda_emulation -Iinclude \
	    $(E)/src/scale_mpi_omp_cuda.cpp $(E)/src/gpu_run.cpp $(B)/mpi_app.o $(COMMON) \
	    -o $(E)/scale_mpi_omp_cuda -lm
	$(PYTHON) tests/run_tests.py --bin $(E) --mpi "$(MPIRUN)" --jobs 2 \
	    --only scale_cuda scale_cuda_sharedmem scale_mpi_omp_cuda

bench: all
	$(PYTHON) bench/benchmark.py --bin $(B) --mpi "$(MPIRUN)" --input ../input.png --factors 10

bench-full: all
	$(PYTHON) bench/benchmark.py --bin $(B) --mpi "$(MPIRUN)"

clean:
	rm -rf build build-sanitize build-emulated
