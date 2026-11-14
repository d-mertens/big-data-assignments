#include "matrix_common.h"
#include "simd_neon.h"

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <n> [repetitions] [warmups]\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int reps = (argc > 2) ? atoi(argv[2]) : 10;
    int warmups = (argc > 3) ? atoi(argv[3]) : 3;

    double *A = allocate_matrix(n);
    double *B = allocate_matrix(n);
    double *C = allocate_matrix(n);

    if (!A || !B || !C) {
        fprintf(stderr, "Error: Memory allocation failed for n=%d\n", n);
        free(A); free(B); free(C);
        return 2;
    }

    generate_dense_matrix(A, n, 123456789ULL);
    generate_dense_matrix(B, n, 987654321ULL);

#ifdef USE_NEON
    const char *method = "Sequential_Vectorized";
#else
    const char *method = "Sequential_Scalar";
#endif

    // Warm-up runs
    for (int w = 0; w < warmups; w++) {
        double t_start = get_time_sec();
#ifdef USE_NEON
        matmul_ikj_neon(A, B, C, n);
#else
        matmul_ikj_scalar(A, B, C, n);
#endif
        double t_end = get_time_sec();
        long rss_kb = get_peak_rss_kb();
        double chk = compute_checksum(C, n);
        printf("%s,%d,1,%d,1,%.9f,%ld,%.6f\n", method, n, w, t_end - t_start, rss_kb, chk);
    }

    // Benchmark repetitions
    for (int r = 0; r < reps; r++) {
        double t_start = get_time_sec();
#ifdef USE_NEON
        matmul_ikj_neon(A, B, C, n);
#else
        matmul_ikj_scalar(A, B, C, n);
#endif
        double t_end = get_time_sec();
        long rss_kb = get_peak_rss_kb();
        double chk = compute_checksum(C, n);
        printf("%s,%d,1,%d,0,%.9f,%ld,%.6f\n", method, n, r, t_end - t_start, rss_kb, chk);
    }

    free(A); free(B); free(C);
    return 0;
}
