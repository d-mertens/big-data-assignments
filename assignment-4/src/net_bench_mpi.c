#include <mpi.h>
#include "mpi_common.h"

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0) {
            fprintf(stderr, "Error: net_bench_mpi requires at least 2 MPI processes.\n");
        }
        MPI_Finalize();
        return 1;
    }

    int partner = size - 1;
    char my_host[MPI_MAX_PROCESSOR_NAME];
    char partner_host[MPI_MAX_PROCESSOR_NAME];
    int my_len = 0;
    MPI_Get_processor_name(my_host, &my_len);

    if (rank == partner) {
        MPI_Send(my_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 100, MPI_COMM_WORLD);
    } else if (rank == 0) {
        MPI_Recv(partner_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, partner, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    const size_t payload_sizes[] = {
        8, 1024, 8192, 65536, 524288, 4194304, 16777216, 67108864
    };
    int num_sizes = (int)(sizeof(payload_sizes) / sizeof(payload_sizes[0]));
    size_t max_bytes = payload_sizes[num_sizes - 1];

    char *buf = (char *)malloc(max_bytes);
    if (!buf) {
        fprintf(stderr, "Rank %d: Failed to allocate %zu bytes\n", rank, max_bytes);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    memset(buf, (rank == 0) ? 0xAA : 0x55, max_bytes);

    int warmups = 5;
    int round_trips = 20;

    if (rank == 0) {
        printf("rank0_host,partner_host,payload_bytes,one_way_latency_us,bandwidth_mib_s,bandwidth_gbps\n");
    }

    for (int s = 0; s < num_sizes; s++) {
        size_t bytes = payload_sizes[s];
        int count = (int)bytes;

        for (int w = 0; w < warmups; w++) {
            if (rank == 0) {
                MPI_Send(buf, count, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, count, MPI_BYTE, partner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == partner) {
                MPI_Recv(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, count, MPI_BYTE, 0, 1, MPI_COMM_WORLD);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        for (int r = 0; r < round_trips; r++) {
            if (rank == 0) {
                MPI_Send(buf, count, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, count, MPI_BYTE, partner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == partner) {
                MPI_Recv(buf, count, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, count, MPI_BYTE, 0, 1, MPI_COMM_WORLD);
            }
        }

        double t1 = MPI_Wtime();
        if (rank == 0) {
            double one_way_sec = (t1 - t0) / (2.0 * (double)round_trips);
            double latency_us = one_way_sec * 1e6;
            double bw_mib_s = ((double)bytes / (1024.0 * 1024.0)) / one_way_sec;
            double bw_gbps = ((double)bytes * 8.0 / 1e9) / one_way_sec;
            printf("%s,%s,%zu,%.3f,%.3f,%.4f\n",
                   my_host, partner_host, bytes, latency_us, bw_mib_s, bw_gbps);
        }
    }

    free(buf);
    MPI_Finalize();
    return 0;
}
