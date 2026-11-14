#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <pthread.h>
#include "matrix_common.h"
#include "simd_neon.h"

typedef struct {
    const double *A;
    const double *B;
    double *C;
    int n;
    int start_row;
    int end_row;
    bool use_neon;
} VerifyWorkerArg;

static void *verify_worker(void *arg) {
    VerifyWorkerArg *w = (VerifyWorkerArg *)arg;
    if (w->start_row >= w->end_row) return NULL;
    if (w->use_neon) {
        matmul_ikj_neon_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
    } else {
        matmul_ikj_scalar_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
    }
    return NULL;
}

static void run_parallel_mult(const double *A, const double *B, double *C, int n, int num_threads, bool use_neon) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    VerifyWorkerArg *args = (VerifyWorkerArg *)malloc((size_t)num_threads * sizeof(VerifyWorkerArg));

    int chunk = n / num_threads;
    int rem = n % num_threads;
    int curr_row = 0;

    for (int t = 0; t < num_threads; t++) {
        int count = chunk + (t < rem ? 1 : 0);
        args[t].A = A;
        args[t].B = B;
        args[t].C = C;
        args[t].n = n;
        args[t].start_row = curr_row;
        args[t].end_row = curr_row + count;
        args[t].use_neon = use_neon;
        curr_row += count;

        pthread_create(&threads[t], NULL, verify_worker, &args[t]);
    }

    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    free(threads);
    free(args);
}

static bool check_matrices(const double *C, const double *C_ref, int n, double tol, const char *test_name) {
    size_t total = (size_t)n * (size_t)n;
    double max_diff = 0.0;
    for (size_t i = 0; i < total; i++) {
        double diff = fabs(C[i] - C_ref[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
        double rel_diff = diff / (fabs(C_ref[i]) + 1e-9);
        if (rel_diff > tol && diff > tol) {
            fprintf(stderr, "FAIL [%s] at index %zu: got %.8f, expected %.8f (diff: %.2e)\n",
                    test_name, i, C[i], C_ref[i], diff);
            return false;
        }
    }
    printf("  [PASS] %-32s (max diff: %.2e)\n", test_name, max_diff);
    return true;
}

int main(void) {
    printf("=================================================================\n");
    printf(" Assignment 3 Correctness & Parallel Verification Suite\n");
    printf("=================================================================\n\n");

    bool all_passed = true;

    // Test 1: Analytical 2x2
    printf("[1/3] Analytical 2x2 Matrix Multiplication Test:\n");
    double A2[4] = { 1.0, 2.0, 3.0, 4.0 };
    double B2[4] = { 5.0, 6.0, 7.0, 8.0 };
    double C2_expected[4] = { 19.0, 22.0, 43.0, 50.0 };
    double C2_actual[4];

    // Scalar p=1,2
    run_parallel_mult(A2, B2, C2_actual, 2, 1, false);
    all_passed &= check_matrices(C2_actual, C2_expected, 2, 1e-12, "2x2 Scalar (p=1)");
    run_parallel_mult(A2, B2, C2_actual, 2, 2, false);
    all_passed &= check_matrices(C2_actual, C2_expected, 2, 1e-12, "2x2 Scalar (p=2)");

    // NEON p=1,2
    run_parallel_mult(A2, B2, C2_actual, 2, 1, true);
    all_passed &= check_matrices(C2_actual, C2_expected, 2, 1e-12, "2x2 NEON (p=1)");
    run_parallel_mult(A2, B2, C2_actual, 2, 2, true);
    all_passed &= check_matrices(C2_actual, C2_expected, 2, 1e-12, "2x2 NEON (p=2)");

    // Test 2: Identity Matrix Test (A * I = A)
    printf("\n[2/3] Identity Matrix Multiplication Test (A * I = A):\n");
    int n_id = 64;
    double *A_id = allocate_matrix(n_id);
    double *I_id = allocate_matrix(n_id);
    double *C_id = allocate_matrix(n_id);

    generate_dense_matrix(A_id, n_id, 42ULL);
    memset(I_id, 0, (size_t)n_id * (size_t)n_id * sizeof(double));
    for (int i = 0; i < n_id; i++) {
        I_id[i * n_id + i] = 1.0;
    }

    run_parallel_mult(A_id, I_id, C_id, n_id, 4, false);
    all_passed &= check_matrices(C_id, A_id, n_id, 1e-12, "64x64 Identity Scalar (p=4)");
    run_parallel_mult(A_id, I_id, C_id, n_id, 8, true);
    all_passed &= check_matrices(C_id, A_id, n_id, 1e-12, "64x64 Identity NEON (p=8)");

    free(A_id); free(I_id); free(C_id);

    // Test 3: Random Matrices across diverse dimensions & thread counts
    printf("\n[3/3] Cross-Verification against Sequential Reference:\n");
    int test_sizes[] = { 4, 31, 64, 127, 256, 512 };
    int num_sizes = sizeof(test_sizes) / sizeof(test_sizes[0]);
    int test_threads[] = { 1, 2, 4, 7, 8, 10, 16 };
    int num_threads_cases = sizeof(test_threads) / sizeof(test_threads[0]);

    for (int s = 0; s < num_sizes; s++) {
        int n = test_sizes[s];
        double *A = allocate_matrix(n);
        double *B = allocate_matrix(n);
        double *C_ref = allocate_matrix(n);
        double *C_test = allocate_matrix(n);

        generate_dense_matrix(A, n, 123456789ULL + n);
        generate_dense_matrix(B, n, 987654321ULL + n);

        // Compute reference sequentially
        matmul_ikj_scalar(A, B, C_ref, n);

        // Check sequential NEON
        matmul_ikj_neon(A, B, C_test, n);
        char label[64];
        snprintf(label, sizeof(label), "n=%d Seq NEON", n);
        all_passed &= check_matrices(C_test, C_ref, n, 1e-11, label);

        // Check parallel scalar and NEON for selected thread counts
        for (int t = 0; t < num_threads_cases; t++) {
            int p = test_threads[t];

            // Parallel scalar
            run_parallel_mult(A, B, C_test, n, p, false);
            snprintf(label, sizeof(label), "n=%d Par Scalar (p=%d)", n, p);
            all_passed &= check_matrices(C_test, C_ref, n, 1e-11, label);

            // Parallel NEON
            run_parallel_mult(A, B, C_test, n, p, true);
            snprintf(label, sizeof(label), "n=%d Par NEON (p=%d)", n, p);
            all_passed &= check_matrices(C_test, C_ref, n, 1e-11, label);
        }

        free(A); free(B); free(C_ref); free(C_test);
    }

    printf("\n=================================================================\n");
    if (all_passed) {
        printf(" [✓] ALL TESTS PASSED SUCCESSFULLY! Correctness verified.\n");
        printf("=================================================================\n");
        return 0;
    } else {
        printf(" [X] SOME VERIFICATION TESTS FAILED.\n");
        printf("=================================================================\n");
        return 1;
    }
}
