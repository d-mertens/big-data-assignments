#include <mpi.h>
#include <stdbool.h>
#include "mpi_common.h"
#include "simd_portable.h"

static void run_dist_matmul(const double *A_full, double *B_buf, double *C_full, int n,
                            int rank, int size, bool use_simd) {
    int *sendcounts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));

    int base_rows = n / size;
    int rem_rows = n % size;
    int offset = 0;
    for (int r = 0; r < size; r++) {
        int rows_r = base_rows + (r < rem_rows ? 1 : 0);
        sendcounts[r] = rows_r * n;
        displs[r] = offset;
        offset += sendcounts[r];
    }

    int local_rows = base_rows + (rank < rem_rows ? 1 : 0);
    int local_elems = sendcounts[rank];

    double *A_local = allocate_matrix_rows(local_rows, n);
    double *C_local = allocate_matrix_rows(local_rows, n);

    MPI_Scatterv(A_full, sendcounts, displs, MPI_DOUBLE,
                 A_local, local_elems, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B_buf, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (local_rows > 0) {
        memset(C_local, 0, (size_t)local_elems * sizeof(double));
        if (use_simd) {
            matmul_ikj_simd_range(A_local, B_buf, C_local, n, 0, local_rows);
        } else {
            matmul_ikj_scalar_range(A_local, B_buf, C_local, n, 0, local_rows);
        }
    }

    MPI_Gatherv(C_local, local_elems, MPI_DOUBLE,
                C_full, sendcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    free(sendcounts);
    free(displs);
    free(A_local);
    free(C_local);
}

static bool check_matrices(const double *C, const double *C_ref, int n, const char *label) {
    size_t total = (size_t)n * (size_t)n;
    double max_diff = 0.0;
    for (size_t i = 0; i < total; i++) {
        double diff = fabs(C[i] - C_ref[i]);
        if (diff > max_diff) max_diff = diff;
        double rel = diff / (fabs(C_ref[i]) + 1e-9);
        if (rel > 1e-11 && diff > 1e-11) {
            fprintf(stderr, "FAIL [%s] idx=%zu: got %.8f expected %.8f\n", label, i, C[i], C_ref[i]);
            return false;
        }
    }
    printf("  [PASS] %-34s (max diff: %.2e)\n", label, max_diff);
    return true;
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool all_passed = true;

    if (rank == 0) {
        printf("=================================================================\n");
        printf(" Assignment 4 Distributed MPI Verification (P=%d, SIMD=%s)\n", size, SIMD_IMPL_NAME);
        printf("=================================================================\n");
    }

    // 1. Analytical 2x2 test
    {
        int n = 2;
        double A2[4] = {1.0, 2.0, 3.0, 4.0};
        double B2[4] = {5.0, 6.0, 7.0, 8.0};
        double E2[4] = {19.0, 22.0, 43.0, 50.0};
        double C2[4] = {0};

        run_dist_matmul(rank == 0 ? A2 : NULL, B2, rank == 0 ? C2 : NULL, n, rank, size, false);
        if (rank == 0) all_passed &= check_matrices(C2, E2, n, "2x2 MPI Scalar");

        run_dist_matmul(rank == 0 ? A2 : NULL, B2, rank == 0 ? C2 : NULL, n, rank, size, true);
        if (rank == 0) all_passed &= check_matrices(C2, E2, n, "2x2 MPI SIMD");
    }

    // 2. Identity test (n=64)
    {
        int n = 64;
        double *A = rank == 0 ? allocate_matrix_rows(n, n) : NULL;
        double *C = rank == 0 ? allocate_matrix_rows(n, n) : NULL;
        double *B = allocate_matrix_rows(n, n);
        if (rank == 0) {
            generate_dense_matrix(A, n, 42ULL);
            memset(B, 0, (size_t)n * (size_t)n * sizeof(double));
            for (int i = 0; i < n; i++) B[i * n + i] = 1.0;
        }
        run_dist_matmul(A, B, C, n, rank, size, true);
        if (rank == 0) all_passed &= check_matrices(C, A, n, "64x64 Identity MPI SIMD");
        if (rank == 0) { free(A); free(C); }
        free(B);
    }

    // 3. Random matrices across odd/prime and power-of-two sizes
    int test_sizes[] = {7, 31, 64, 127, 256, 512};
    int num_sizes = (int)(sizeof(test_sizes) / sizeof(test_sizes[0]));
    for (int s = 0; s < num_sizes; s++) {
        int n = test_sizes[s];
        double *A = rank == 0 ? allocate_matrix_rows(n, n) : NULL;
        double *C = rank == 0 ? allocate_matrix_rows(n, n) : NULL;
        double *C_ref = rank == 0 ? allocate_matrix_rows(n, n) : NULL;
        double *B = allocate_matrix_rows(n, n);

        if (rank == 0) {
            generate_dense_matrix(A, n, 123456789ULL + (uint64_t)n);
            generate_dense_matrix(B, n, 987654321ULL + (uint64_t)n);
            matmul_ikj_scalar(A, B, C_ref, n);
        }

        char lbl[64];
        run_dist_matmul(A, B, C, n, rank, size, false);
        if (rank == 0) {
            snprintf(lbl, sizeof(lbl), "n=%d MPI Scalar (P=%d)", n, size);
            all_passed &= check_matrices(C, C_ref, n, lbl);
        }

        run_dist_matmul(A, B, C, n, rank, size, true);
        if (rank == 0) {
            snprintf(lbl, sizeof(lbl), "n=%d MPI SIMD (P=%d)", n, size);
            all_passed &= check_matrices(C, C_ref, n, lbl);
        }

        if (rank == 0) { free(A); free(C); free(C_ref); }
        free(B);
    }

    int pass_flag = all_passed ? 1 : 0;
    MPI_Bcast(&pass_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=================================================================\n");
        if (pass_flag) {
            printf(" [✓] ALL DISTRIBUTED MPI TESTS PASSED!\n");
        } else {
            printf(" [X] SOME DISTRIBUTED MPI TESTS FAILED.\n");
        }
        printf("=================================================================\n");
    }

    MPI_Finalize();
    return pass_flag ? 0 : 1;
}
