#include <mpi.h>
#include "mpi_common.h"
#include "simd_portable.h"

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char proc_name[MPI_MAX_PROCESSOR_NAME];
    int name_len = 0;
    MPI_Get_processor_name(proc_name, &name_len);

    if (argc < 3) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s <n> <num_nodes> [repetitions] [warmups]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    int n = atoi(argv[1]);
    int num_nodes = atoi(argv[2]);
    int reps = (argc > 3) ? atoi(argv[3]) : 10;
    int warmups = (argc > 4) ? atoi(argv[4]) : 3;

    if (n <= 0 || num_nodes <= 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: n and num_nodes must be positive integers.\n");
        }
        MPI_Finalize();
        return 1;
    }

    int *sendcounts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    if (!sendcounts || !displs) {
        fprintf(stderr, "Rank %d: Failed to allocate scatter metadata\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    int base_rows = n / size;
    int rem_rows = n % size;
    int offset_elems = 0;
    for (int r = 0; r < size; r++) {
        int rows_r = base_rows + (r < rem_rows ? 1 : 0);
        sendcounts[r] = rows_r * n;
        displs[r] = offset_elems;
        offset_elems += sendcounts[r];
    }

    int local_rows = base_rows + (rank < rem_rows ? 1 : 0);
    int local_elems = sendcounts[rank];

    double *A_full = NULL;
    double *C_full = NULL;
    double *B_buf = allocate_matrix_rows(n, n);
    double *A_local = allocate_matrix_rows(local_rows, n);
    double *C_local = allocate_matrix_rows(local_rows, n);

    if (!B_buf || !A_local || !C_local) {
        fprintf(stderr, "Rank %d (%s): Memory allocation failed for n=%d\n", rank, proc_name, n);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    if (rank == 0) {
        A_full = allocate_matrix_rows(n, n);
        C_full = allocate_matrix_rows(n, n);
        if (!A_full || !C_full) {
            fprintf(stderr, "Rank 0: Full matrix allocation failed for n=%d\n", n);
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
        generate_dense_matrix(A_full, n, 123456789ULL);
        generate_dense_matrix(B_buf, n, 987654321ULL);
    }

#ifdef USE_SIMD
    const char *method = "Distributed_MPI_Vectorized";
    const char *simd_impl = SIMD_IMPL_NAME;
#else
    const char *method = "Distributed_MPI_Scalar";
    const char *simd_impl = "None";
#endif

    // Logical payload bytes transferred across ranks (MiB = 1048576 bytes):
    // Scatterv A sends (n*n - sendcounts[0]) doubles off-rank,
    // Bcast B sends (size - 1) * n * n doubles logically to peer ranks,
    // Gatherv C receives (n*n - sendcounts[0]) doubles from peers.
    double bytes_scatter = (double)((size_t)n * (size_t)n - (size_t)sendcounts[0]) * sizeof(double);
    double bytes_bcast = (double)(size - 1) * (double)((size_t)n * (size_t)n) * sizeof(double);
    double bytes_gather = bytes_scatter;
    double total_bytes_mib = (bytes_scatter + bytes_bcast + bytes_gather) / (1024.0 * 1024.0);

    long *all_rss_kb = (rank == 0) ? (long *)malloc((size_t)size * sizeof(long)) : NULL;

    int total_runs = warmups + reps;
    for (int run = 0; run < total_runs; run++) {
        int is_warmup = (run < warmups) ? 1 : 0;
        int idx = is_warmup ? run : (run - warmups);

        if (rank == 0) {
            memset(C_full, 0, (size_t)n * (size_t)n * sizeof(double));
        }

        // Phase 0: Pre-run synchronization outside timed region
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        // Phase 1: Data Transfer (Scatter A strips + Broadcast B)
        MPI_Scatterv(A_full, sendcounts, displs, MPI_DOUBLE,
                     A_local, local_elems, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(B_buf, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        double dt_transfer = t1 - t0;

        // Phase 2: Independent Local Compute
        if (local_rows > 0) {
            memset(C_local, 0, (size_t)local_elems * sizeof(double));
#ifdef USE_SIMD
            matmul_ikj_simd_range(A_local, B_buf, C_local, n, 0, local_rows);
#else
            matmul_ikj_scalar_range(A_local, B_buf, C_local, n, 0, local_rows);
#endif
        }
        double t2 = MPI_Wtime();
        double dt_compute = t2 - t1;

        // Barrier isolates straggler compute wait before measuring Gatherv collection
        MPI_Barrier(MPI_COMM_WORLD);
        double t2b = MPI_Wtime();

        // Phase 3: Result Collection
        MPI_Gatherv(C_local, local_elems, MPI_DOUBLE,
                    C_full, sendcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t3 = MPI_Wtime();
        double dt_collect = t3 - t2b;
        double dt_e2e = t3 - t0;

        double transfer_max = 0.0, compute_max = 0.0, compute_sum = 0.0;
        MPI_Reduce(&dt_transfer, &transfer_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&dt_compute, &compute_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&dt_compute, &compute_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        long local_rss_kb = get_peak_rss_kb();
        MPI_Gather(&local_rss_kb, 1, MPI_LONG, all_rss_kb, 1, MPI_LONG, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double compute_mean = compute_sum / (double)size;
            double rank0_rss_mb = (double)all_rss_kb[0] / 1024.0;
            double worker_max_rss_mb = rank0_rss_mb;
            double total_cluster_rss_mb = 0.0;
            for (int r = 0; r < size; r++) {
                double rss_mb = (double)all_rss_kb[r] / 1024.0;
                total_cluster_rss_mb += rss_mb;
                if (rss_mb > worker_max_rss_mb) {
                    worker_max_rss_mb = rss_mb;
                }
            }
            double chk = compute_checksum(C_full, n);
            printf("%s,%s,%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.4f,%.3f,%.3f,%.3f,%.6f\n",
                   method, simd_impl, n, num_nodes, size, idx, is_warmup,
                   dt_e2e, transfer_max, compute_max, compute_mean, dt_collect,
                   total_bytes_mib, rank0_rss_mb, worker_max_rss_mb, total_cluster_rss_mb, chk);
        }
    }

    if (rank == 0) {
        free(all_rss_kb);
        free(A_full);
        free(C_full);
    }
    free(sendcounts);
    free(displs);
    free(B_buf);
    free(A_local);
    free(C_local);

    MPI_Finalize();
    return 0;
}
