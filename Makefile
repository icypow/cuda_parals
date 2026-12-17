CXX ?= g++
MPICXX ?= mpicxx
OPT ?= -O3
ARCH ?= sm_60

ifeq ($(shell uname -m),ppc64le)
  DEFAULT_CPU_ARCH = -mcpu=power8 -mtune=power8
else
  DEFAULT_CPU_ARCH = -march=native
endif

CPU_ARCH = $(if $(filter sm_%,$(ARCH)),$(DEFAULT_CPU_ARCH),$(ARCH))
CXXFLAGS = $(OPT) $(CPU_ARCH) -Wall -Wextra $(if $(filter 1,$(PROFILE)),-DTASK2_PROFILE)
LDLIBS   = -lm

all: task2_seq task2_omp

mpi: task2_mpi task2_hybrid

task2_seq: src/task2_seq.cpp src/common.h src/cpu_profile.h
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

task2_omp: src/task2_omp.cpp src/common.h src/cpu_profile.h
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $< $(LDLIBS)

task2_mpi: src/task2_mpi.cpp src/common.h src/cpu_profile.h
	$(MPICXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

task2_hybrid: src/task2_hybrid.cpp src/common.h src/cpu_profile.h
	$(MPICXX) $(CXXFLAGS) -fopenmp -o $@ $< $(LDLIBS)

clean:
	rm -f task2_seq task2_omp task2_mpi task2_hybrid task2_gpu

.PHONY: all mpi clean

# CUDA has its own architecture setting. CPU targets also accept ARCH=-march=...
NVCC ?= nvcc
HOST_COMP ?= mpicc
CUDA_ARCH = $(if $(filter sm_%,$(ARCH)),$(ARCH),sm_60)

gpu: task2_gpu

task2_gpu: src/task2_gpu.cu src/common.h
	$(NVCC) -std=c++11 -O3 -arch=$(CUDA_ARCH) -ccbin=$(HOST_COMP) -o $@ $< -lstdc++ -lm

.PHONY: gpu
