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
} ThreadWorkerArg;

static void *thread_worker(void *arg) {
    ThreadWorkerArg *w = (ThreadWorkerArg *)arg;
    if (w->start_row >= w->end_row) {
        return NULL;
    }
#ifdef USE_NEON
    matmul_ikj_neon_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
#else
    matmul_ikj_scalar_range(w->A, w->B, w->C, w->n, w->start_row, w->end_row);
#endif
    return NULL;
}

static void matmul_parallel(const double *A, const double *B, double *C, int n, int num_threads) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));

    pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    ThreadWorkerArg *args = (ThreadWorkerArg *)malloc((size_t)num_threads * sizeof(ThreadWorkerArg));

    if (!threads || !args) {
        fprintf(stderr, "Error: Failed to allocate thread descriptors\n");
        free(threads); free(args);
        return;
    }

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
        curr_row += count;

        pthread_create(&threads[t], NULL, thread_worker, &args[t]);
    }

    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    free(threads);
    free(args);
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <n> <threads> [repetitions] [warmups]\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int num_threads = atoi(argv[2]);
    int reps = (argc > 3) ? atoi(argv[3]) : 10;
    int warmups = (argc > 4) ? atoi(argv[4]) : 3;

    if (num_threads < 1) {
        fprintf(stderr, "Error: threads must be >= 1\n");
        return 1;
    }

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
    const char *method = "Parallel_Vectorized";
#else
    const char *method = "Parallel_Scalar";
#endif

    // Warm-up runs
    for (int w = 0; w < warmups; w++) {
        double t_start = get_time_sec();
        matmul_parallel(A, B, C, n, num_threads);
        double t_end = get_time_sec();
        long rss_kb = get_peak_rss_kb();
        double chk = compute_checksum(C, n);
        printf("%s,%d,%d,%d,1,%.9f,%ld,%.6f\n", method, n, num_threads, w, t_end - t_start, rss_kb, chk);
    }

    // Benchmark repetitions
    for (int r = 0; r < reps; r++) {
        double t_start = get_time_sec();
        matmul_parallel(A, B, C, n, num_threads);
        double t_end = get_time_sec();
        long rss_kb = get_peak_rss_kb();
        double chk = compute_checksum(C, n);
        printf("%s,%d,%d,%d,0,%.9f,%ld,%.6f\n", method, n, num_threads, r, t_end - t_start, rss_kb, chk);
    }

    free(A); free(B); free(C);
    return 0;
}
