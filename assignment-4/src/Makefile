# Portable Makefile for Apple Clang (macOS ARM64) and GCC (Linux x86-64/ARM64)
CC ?= cc
MPICC ?= mpicc

# Detect Clang vs GCC for vectorization-disable flag
IS_CLANG := $(shell $(CC) --version 2>/dev/null | grep -qi clang && echo 1 || echo 0)
ifeq ($(IS_CLANG),1)
    NO_VEC_FLAG = -fno-vectorize
else
    NO_VEC_FLAG = -fno-tree-vectorize
endif

# Enable -march=native on GCC/Linux or x86-64; Apple Clang arm64 enables NEON by default
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Linux)
    SIMD_ARCH_FLAG = -march=native
    PLATFORM_DEFS = -D_POSIX_C_SOURCE=200112L -D_GNU_SOURCE
else ifeq ($(UNAME_M),x86_64)
    SIMD_ARCH_FLAG = -march=native
    PLATFORM_DEFS = -D_DARWIN_C_SOURCE -D_POSIX_C_SOURCE=200112L -D_GNU_SOURCE
else
    SIMD_ARCH_FLAG =
    PLATFORM_DEFS = -D_DARWIN_C_SOURCE -D_POSIX_C_SOURCE=200112L -D_GNU_SOURCE
endif

CFLAGS_BASE = -O3 -std=c99 -Wall -Wextra $(PLATFORM_DEFS)
PTHREAD_FLAGS = -lpthread
MATH_FLAGS = -lm

all: baselines mpi

baselines: baselines_node0_scalar baselines_node0_simd

mpi: dist_mpi_scalar dist_mpi_vector net_bench_mpi verify_mpi

baselines_node0_scalar: baselines_node0.c mpi_common.h simd_portable.h
	$(CC) $(CFLAGS_BASE) $(NO_VEC_FLAG) -o baselines_node0_scalar baselines_node0.c $(PTHREAD_FLAGS) $(MATH_FLAGS)

baselines_node0_simd: baselines_node0.c mpi_common.h simd_portable.h
	$(CC) $(CFLAGS_BASE) $(SIMD_ARCH_FLAG) -DUSE_SIMD -o baselines_node0_simd baselines_node0.c $(PTHREAD_FLAGS) $(MATH_FLAGS)

dist_mpi_scalar: dist_matmul_mpi.c mpi_common.h simd_portable.h
	$(MPICC) $(CFLAGS_BASE) $(NO_VEC_FLAG) -o dist_mpi_scalar dist_matmul_mpi.c $(MATH_FLAGS)

dist_mpi_vector: dist_matmul_mpi.c mpi_common.h simd_portable.h
	$(MPICC) $(CFLAGS_BASE) $(SIMD_ARCH_FLAG) -DUSE_SIMD -o dist_mpi_vector dist_matmul_mpi.c $(MATH_FLAGS)

net_bench_mpi: net_bench_mpi.c mpi_common.h
	$(MPICC) $(CFLAGS_BASE) -o net_bench_mpi net_bench_mpi.c $(MATH_FLAGS)

verify_mpi: verify_mpi.c mpi_common.h simd_portable.h
	$(MPICC) $(CFLAGS_BASE) $(SIMD_ARCH_FLAG) -o verify_mpi verify_mpi.c $(MATH_FLAGS)

verify-baselines: baselines_node0_simd
	./baselines_node0_simd verify

clean:
	rm -f baselines_node0_scalar baselines_node0_simd dist_mpi_scalar dist_mpi_vector net_bench_mpi verify_mpi *.o

.PHONY: all baselines mpi verify-baselines clean
