#ifndef SIMD_NEON_H
#define SIMD_NEON_H

#include "matrix_common.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HAS_NEON 1

static inline void matmul_ikj_neon_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        int i_offset = i * n;
        for (int k = 0; k < n; k++) {
            double a_ik = A[i_offset + k];
            int k_offset = k * n;
            float64x2_t v_a = vdupq_n_f64(a_ik);
            int j = 0;

            // Unroll by 4 elements (two 128-bit NEON vector registers)
            for (; j <= n - 4; j += 4) {
                float64x2_t v_b0 = vld1q_f64(&B[k_offset + j]);
                float64x2_t v_b1 = vld1q_f64(&B[k_offset + j + 2]);
                float64x2_t v_c0 = vld1q_f64(&C[i_offset + j]);
                float64x2_t v_c1 = vld1q_f64(&C[i_offset + j + 2]);

                v_c0 = vfmaq_f64(v_c0, v_a, v_b0);
                v_c1 = vfmaq_f64(v_c1, v_a, v_b1);

                vst1q_f64(&C[i_offset + j], v_c0);
                vst1q_f64(&C[i_offset + j + 2], v_c1);
            }

            // Cleanup loop for remaining elements
            for (; j < n; j++) {
                C[i_offset + j] += a_ik * B[k_offset + j];
            }
        }
    }
}

#else
#define HAS_NEON 0

static inline void matmul_ikj_neon_range(const double *A, const double *B, double *C, int n, int start_row, int end_row) {
    matmul_ikj_scalar_range(A, B, C, n, start_row, end_row);
}

#endif

static inline void matmul_ikj_neon(const double *A, const double *B, double *C, int n) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    matmul_ikj_neon_range(A, B, C, n, 0, n);
}

#endif // SIMD_NEON_H
