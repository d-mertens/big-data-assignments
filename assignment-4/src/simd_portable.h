#ifndef SIMD_PORTABLE_H
#define SIMD_PORTABLE_H

#include "mpi_common.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SIMD_IMPL_NAME "AVX2_FMA_256bit"

static inline void matmul_ikj_simd_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        int i_offset = i * n;
        for (int k = 0; k < n; k++) {
            double a_ik = A[i_offset + k];
            int k_offset = k * n;
            __m256d v_a = _mm256_set1_pd(a_ik);
            int j = 0;

            // Unroll by 8 doubles (two 256-bit AVX2 registers per step)
            for (; j <= n - 8; j += 8) {
                __m256d vb0 = _mm256_loadu_pd(&B[k_offset + j]);
                __m256d vb1 = _mm256_loadu_pd(&B[k_offset + j + 4]);
                __m256d vc0 = _mm256_loadu_pd(&C[i_offset + j]);
                __m256d vc1 = _mm256_loadu_pd(&C[i_offset + j + 4]);

                vc0 = _mm256_fmadd_pd(v_a, vb0, vc0);
                vc1 = _mm256_fmadd_pd(v_a, vb1, vc1);

                _mm256_storeu_pd(&C[i_offset + j], vc0);
                _mm256_storeu_pd(&C[i_offset + j + 4], vc1);
            }

            // Cleanup loop for trailing columns
            for (; j < n; j++) {
                C[i_offset + j] += a_ik * B[k_offset + j];
            }
        }
    }
}

#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define SIMD_IMPL_NAME "ARM_NEON_128bit"

static inline void matmul_ikj_simd_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        int i_offset = i * n;
        for (int k = 0; k < n; k++) {
            double a_ik = A[i_offset + k];
            int k_offset = k * n;
            float64x2_t v_a = vdupq_n_f64(a_ik);
            int j = 0;

            // Unroll by 4 doubles (two 128-bit NEON registers per step)
            for (; j <= n - 4; j += 4) {
                float64x2_t vb0 = vld1q_f64(&B[k_offset + j]);
                float64x2_t vb1 = vld1q_f64(&B[k_offset + j + 2]);
                float64x2_t vc0 = vld1q_f64(&C[i_offset + j]);
                float64x2_t vc1 = vld1q_f64(&C[i_offset + j + 2]);

                vc0 = vfmaq_f64(vc0, v_a, vb0);
                vc1 = vfmaq_f64(vc1, v_a, vb1);

                vst1q_f64(&C[i_offset + j], vc0);
                vst1q_f64(&C[i_offset + j + 2], vc1);
            }

            // Cleanup loop for trailing columns
            for (; j < n; j++) {
                C[i_offset + j] += a_ik * B[k_offset + j];
            }
        }
    }
}

#else
#define SIMD_IMPL_NAME "Scalar_Fallback"

static inline void matmul_ikj_simd_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    matmul_ikj_scalar_range(A, B, C, n, start_row, end_row);
}

#endif

static inline void matmul_ikj_simd(const double *A, const double *B, double *C, int n) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    matmul_ikj_simd_range(A, B, C, n, 0, n);
}

#endif // SIMD_PORTABLE_H
