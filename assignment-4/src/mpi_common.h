#ifndef MPI_COMMON_H
#define MPI_COMMON_H

#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include <math.h>

#define LCG_MULTIPLIER 6364136223846793005ULL
#define LCG_ADDEND 1ULL
#define DIVISOR 9007199254740992.0 // 2^53
#define ALIGNMENT_BYTES 64

static inline uint64_t lcg_next(uint64_t *state) {
    *state = (*state * LCG_MULTIPLIER) + LCG_ADDEND;
    return *state;
}

static inline double lcg_double(uint64_t *state) {
    uint64_t val = lcg_next(state) >> 11;
    return (double)val / DIVISOR;
}

static inline double *allocate_matrix_rows(int rows, int cols) {
    size_t count = (size_t)rows * (size_t)cols;
    size_t size = (count > 0 ? count : 1) * sizeof(double);
    void *ptr = NULL;
    int res = posix_memalign(&ptr, ALIGNMENT_BYTES, size);
    if (res != 0 || ptr == NULL) {
        return (double *)malloc(size);
    }
    return (double *)ptr;
}

static inline void generate_dense_matrix(double *mat, int n, uint64_t seed) {
    uint64_t state = seed;
    size_t total = (size_t)n * (size_t)n;
    for (size_t i = 0; i < total; i++) {
        mat[i] = lcg_double(&state);
    }
}

static inline double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline long get_peak_rss_kb(void) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__) && defined(__MACH__)
    return usage.ru_maxrss / 1024;
#else
    return usage.ru_maxrss;
#endif
}

static inline double compute_checksum(const double *mat, int n) {
    double sum = 0.0;
    size_t total = (size_t)n * (size_t)n;
    for (size_t i = 0; i < total; i++) {
        sum += mat[i];
    }
    return sum;
}

/* Assignment 1 canonical basic i-j-k matrix multiplication */
static inline void matmul_ijk_scalar(const double *A, const double *B, double *C, int n) {
    for (int i = 0; i < n; i++) {
        int i_offset = i * n;
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += A[i_offset + k] * B[k * n + j];
            }
            C[i_offset + j] = sum;
        }
    }
}

/* Assignment 3 optimized scalar i-k-j over [start_row, end_row) */
static inline void matmul_ikj_scalar_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        int i_offset = i * n;
        for (int k = 0; k < n; k++) {
            double a_ik = A[i_offset + k];
            int k_offset = k * n;
            for (int j = 0; j < n; j++) {
                C[i_offset + j] += a_ik * B[k_offset + j];
            }
        }
    }
}

static inline void matmul_ikj_scalar(const double *A, const double *B, double *C, int n) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    matmul_ikj_scalar_range(A, B, C, n, 0, n);
}

#endif // MPI_COMMON_H
