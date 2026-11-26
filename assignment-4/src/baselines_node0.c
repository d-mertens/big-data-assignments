#include <pthread.h>
#include <stdbool.h>
#include "mpi_common.h"
#include "simd_portable.h"

typedef struct {
    const double *A;
    const double *B;
    double *C;
    int n;
    int start_row;
    int end_row;
    bool use_simd;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *w = (WorkerArg *)arg;
    if (w->start_row >= w->end_row) {
        return NULL;
    }
    if (w->use_simd) {
        matmul_ikj_simd_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
    } else {
        matmul_ikj_scalar_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
    }
    return NULL;
}

static void matmul_pthreads(const double *A, const double *B, double *C, int n, int num_threads, bool use_simd) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    WorkerArg *args = (WorkerArg *)malloc((size_t)num_threads * sizeof(WorkerArg));

    int chunk = n / num_threads;
    int rem = n % num_threads;
    int curr = 0;

    for (int t = 0; t < num_threads; t++) {
        int cnt = chunk + (t < rem ? 1 : 0);
        args[t].A = A;
        args[t].B = B;
        args[t].C = C;
        args[t].n = n;
        args[t].start_row = curr;
        args[t].end_row = curr + cnt;
        args[t].use_simd = use_simd;
        curr += cnt;
        pthread_create(&threads[t], NULL, worker_fn, &args[t]);
    }
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(args);
}

static bool check_close(const double *C, const double *ref, int n, const char *label) {
    size_t total = (size_t)n * (size_t)n;
    double max_diff = 0.0;
    for (size_t i = 0; i < total; i++) {
        double diff = fabs(C[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
        double rel = diff / (fabs(ref[i]) + 1e-9);
        if (rel > 1e-11 && diff > 1e-11) {
            fprintf(stderr, "FAIL [%s] idx=%zu: got %.8f expected %.8f\n", label, i, C[i], ref[i]);
            return false;
        }
    }
    printf("  [PASS] %-30s (max diff: %.2e)\n", label, max_diff);
    return true;
}

static int run_verify(void) {
    printf("=== Node-0 Baseline & SIMD Verification (%s) ===\n", SIMD_IMPL_NAME);
    bool ok = true;

    double A2[4] = {1.0, 2.0, 3.0, 4.0};
    double B2[4] = {5.0, 6.0, 7.0, 8.0};
    double E2[4] = {19.0, 22.0, 43.0, 50.0};
    double C2[4];
    matmul_ikj_simd(A2, B2, C2, 2);
    ok &= check_close(C2, E2, 2, "2x2 SIMD");
    matmul_pthreads(A2, B2, C2, 2, 2, true);
    ok &= check_close(C2, E2, 2, "2x2 Pthreads SIMD (p=2)");

    int sizes[] = {31, 64, 127};
    for (int s = 0; s < 3; s++) {
        int n = sizes[s];
        double *A = allocate_matrix_rows(n, n);
        double *B = allocate_matrix_rows(n, n);
        double *C_ref = allocate_matrix_rows(n, n);
        double *C_test = allocate_matrix_rows(n, n);
        generate_dense_matrix(A, n, 123456789ULL + (uint64_t)n);
        generate_dense_matrix(B, n, 987654321ULL + (uint64_t)n);

        matmul_ijk_scalar(A, B, C_ref, n);

        char lbl[64];
        matmul_ikj_scalar(A, B, C_test, n);
        snprintf(lbl, sizeof(lbl), "n=%d Seq Scalar", n);
        ok &= check_close(C_test, C_ref, n, lbl);

        matmul_ikj_simd(A, B, C_test, n);
        snprintf(lbl, sizeof(lbl), "n=%d Seq SIMD", n);
        ok &= check_close(C_test, C_ref, n, lbl);

        matmul_pthreads(A, B, C_test, n, 2, false);
        snprintf(lbl, sizeof(lbl), "n=%d Pthreads Scalar (p=2)", n);
        ok &= check_close(C_test, C_ref, n, lbl);

        matmul_pthreads(A, B, C_test, n, 4, true);
        snprintf(lbl, sizeof(lbl), "n=%d Pthreads SIMD (p=4)", n);
        ok &= check_close(C_test, C_ref, n, lbl);

        free(A); free(B); free(C_ref); free(C_test);
    }

    return ok ? 0 : 1;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <a1_ijk|seq_scalar|seq_simd|par_scalar|par_simd|verify> [n] [threads] [reps] [warmups]\n", argv[0]);
        return 1;
    }

    const char *mode = argv[1];
    if (strcmp(mode, "verify") == 0) {
        return run_verify();
    }

    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mode> <n> [threads] [reps] [warmups]\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[2]);
    int threads = (argc > 3) ? atoi(argv[3]) : 1;
    int reps = (argc > 4) ? atoi(argv[4]) : 10;
    int warmups = (argc > 5) ? atoi(argv[5]) : 3;

    double *A = allocate_matrix_rows(n, n);
    double *B = allocate_matrix_rows(n, n);
    double *C = allocate_matrix_rows(n, n);
    if (!A || !B || !C) {
        fprintf(stderr, "Memory allocation failed for n=%d\n", n);
        free(A); free(B); free(C);
        return 2;
    }

    generate_dense_matrix(A, n, 123456789ULL);
    generate_dense_matrix(B, n, 987654321ULL);

    const char *method = mode;
    const char *simd_impl = "None";
    if (strcmp(mode, "a1_ijk") == 0) method = "A1_Basic_IJK";
    else if (strcmp(mode, "seq_scalar") == 0) method = "A3_Seq_Scalar";
    else if (strcmp(mode, "seq_simd") == 0) { method = "A3_Seq_SIMD"; simd_impl = SIMD_IMPL_NAME; }
    else if (strcmp(mode, "par_scalar") == 0) method = "A3_Pthreads_Scalar";
    else if (strcmp(mode, "par_simd") == 0) { method = "A3_Pthreads_SIMD"; simd_impl = SIMD_IMPL_NAME; }
    else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        free(A); free(B); free(C);
        return 1;
    }

    int total_runs = warmups + reps;
    for (int run = 0; run < total_runs; run++) {
        int is_warmup = (run < warmups) ? 1 : 0;
        int idx = is_warmup ? run : (run - warmups);

        double t0 = get_time_sec();
        if (strcmp(mode, "a1_ijk") == 0) {
            matmul_ijk_scalar(A, B, C, n);
        } else if (strcmp(mode, "seq_scalar") == 0) {
            matmul_ikj_scalar(A, B, C, n);
        } else if (strcmp(mode, "seq_simd") == 0) {
            matmul_ikj_simd(A, B, C, n);
        } else if (strcmp(mode, "par_scalar") == 0) {
            matmul_pthreads(A, B, C, n, threads, false);
        } else if (strcmp(mode, "par_simd") == 0) {
            matmul_pthreads(A, B, C, n, threads, true);
        }
        double t1 = get_time_sec();
        double rss_mb = (double)get_peak_rss_kb() / 1024.0;
        double chk = compute_checksum(C, n);

        printf("%s,%s,%d,%d,%d,%d,%.9f,%.3f,%.6f\n",
               method, simd_impl, n, threads, idx, is_warmup, t1 - t0, rss_mb, chk);
    }

    free(A); free(B); free(C);
    return 0;
}
