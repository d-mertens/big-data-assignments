#include "topo_algorithms.h"

static volatile uint64_t CHECKSUM_SINK = 0;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile(double *sorted, int n, double p) {
    if (n == 1) return sorted[0];
    double idx = (p / 100.0) * (double)(n - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);
    if (lo == hi) return sorted[lo];
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static void summarize_times(double *times, int reps, double *med, double *iqr, double *tmin, double *tmax) {
    qsort(times, (size_t)reps, sizeof(double), cmp_double);
    *med = percentile(times, reps, 50.0);
    *iqr = percentile(times, reps, 75.0) - percentile(times, reps, 25.0);
    *tmin = times[0];
    *tmax = times[reps - 1];
}

/* --------------------------------------------------------------------------
 * Mode 1: Concrete 8-task Big Data ETL scheduling DAG example
 * -------------------------------------------------------------------------- */
static void run_example(void) {
    static const char *NAMES[8] = {
        "T0_Ingest", "T1_CleanLogs", "T2_ParseEvents", "T3_JoinUsers",
        "T4_Aggregate", "T5_TrainModel", "T6_BuildReport", "T7_Publish"
    };
    DirectedEdge edges[10] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 3}, {2, 4},
        {3, 5}, {4, 5}, {4, 6}, {5, 7}, {6, 7}
    };

    GraphCSR g;
    build_csr_from_edges(8, 10, edges, &g);
    uint32_t order[8], level[8];
    TopoResult rk = kahn_csr(&g, order, level);
    TopoResult rd = dfs_csr(&g, order, NULL, NULL);

    printf("=== Acyclic 8-Task ETL DAG (V=8, E=10) ===\n");
    printf("Kahn has_cycle=%d processed=%u edges_scanned=%llu num_levels=%u\n",
           rk.has_cycle, rk.processed, (unsigned long long)rk.edges_scanned, rk.num_levels);
    printf("Kahn topological order:");
    for (uint32_t i = 0; i < 8; i++) {
        printf(" %s(L%u)", NAMES[order[i]], level[order[i]]);
    }
    printf("\n");

    printf("Stages:\n");
    for (uint32_t l = 0; l < rk.num_levels; l++) {
        printf("  Stage %u:", l + 1);
        for (uint32_t u = 0; u < 8; u++) {
            if (level[u] == l) {
                printf(" %s", NAMES[u]);
            }
        }
        printf("\n");
    }

    rd = dfs_csr(&g, order, NULL, NULL);
    printf("DFS has_cycle=%d processed=%u edges_scanned=%llu order:",
           rd.has_cycle, rd.processed, (unsigned long long)rd.edges_scanned);
    for (uint32_t i = 0; i < 8; i++) {
        printf(" %s", NAMES[order[i]]);
    }
    printf("\n");
    free_csr(&g);

    DirectedEdge cyc_edges[11] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 3}, {2, 4},
        {3, 5}, {4, 5}, {4, 6}, {5, 7}, {6, 7}, {7, 2}
    };
    build_csr_from_edges(8, 11, cyc_edges, &g);
    uint32_t w[10], wl = 0;
    rk = kahn_csr(&g, order, level);
    rd = dfs_csr(&g, order, w, &wl);

    printf("\n=== Cyclic 8-Task ETL Graph (+ edge T7_Publish -> T2_ParseEvents) ===\n");
    printf("Kahn has_cycle=%d processed=%u blocked=%u edges_scanned=%llu\n",
           rk.has_cycle, rk.processed, 8U - rk.processed, (unsigned long long)rk.edges_scanned);
    printf("Kahn scheduled before deadlock:");
    for (uint32_t i = 0; i < rk.processed; i++) {
        printf(" %s", NAMES[order[i]]);
    }
    printf("\n");
    printf("DFS has_cycle=%d processed=%u edges_scanned=%llu witness_len=%u cycle:",
           rd.has_cycle, rd.processed, (unsigned long long)rd.edges_scanned, wl);
    for (uint32_t i = 0; i < wl; i++) {
        printf("%s%s", (i == 0 ? " " : " -> "), NAMES[w[i]]);
    }
    printf("\n");
    free_csr(&g);
}

/* --------------------------------------------------------------------------
 * Mode 2: Sparse & Dense Scaling Sweep on CSR (Kahn vs Iterative 3-color DFS)
 * -------------------------------------------------------------------------- */
static void bench_csr_pair(FILE *fp, const char *regime, double param,
                           const GraphCSR *g, uint32_t *order, uint32_t *level) {
    TopoResult r_check = kahn_csr(g, order, level);
    if (r_check.has_cycle || !validate_topo_order_csr(g, order)) {
        fprintf(stderr, "FATAL: kahn validation failed (%s, p=%g, V=%u)\n", regime, param, g->V);
        exit(1);
    }

    for (int alg = 0; alg < 2; alg++) {
        const char *alg_name = (alg == 0) ? "kahn" : "dfs";
        /* Warm-up (2 calls) */
        for (int w = 0; w < 2; w++) {
            TopoResult wr = (alg == 0) ? kahn_csr(g, order, level) : dfs_csr(g, order, NULL, NULL);
            CHECKSUM_SINK ^= wr.checksum;
        }
        /* Probe to pick repetition count */
        double t0 = get_time_sec();
        TopoResult pr = (alg == 0) ? kahn_csr(g, order, level) : dfs_csr(g, order, NULL, NULL);
        double dt = get_time_sec() - t0;
        CHECKSUM_SINK ^= pr.checksum;

        int reps = (dt < 0.005) ? 11 : ((dt < 0.1) ? 7 : 5);
        double times[11];
        TopoResult last = pr;
        for (int r = 0; r < reps; r++) {
            double s = get_time_sec();
            last = (alg == 0) ? kahn_csr(g, order, level) : dfs_csr(g, order, NULL, NULL);
            double e = get_time_sec();
            times[r] = e - s;
            CHECKSUM_SINK ^= last.checksum;
        }
        if (last.has_cycle || !validate_topo_order_csr(g, order)) {
            fprintf(stderr, "FATAL: %s validation failed (V=%u)\n", alg_name, g->V);
            exit(1);
        }

        double med, iqr, tmin, tmax;
        summarize_times(times, reps, &med, &iqr, &tmin, &tmax);
        size_t sbytes = csr_bytes(g);
        fprintf(fp, "%s,%.4f,%u,%llu,%s,%d,%.9f,%.9f,%.9f,%.9f,%llu,%u,%zu,%llu\n",
                regime, param, g->V, (unsigned long long)g->E, alg_name, reps,
                med, iqr, tmin, tmax,
                (unsigned long long)last.edges_scanned, last.num_levels,
                sbytes, (unsigned long long)last.checksum);
        fflush(fp);
        printf("  [%s param=%.2f] V=%7u E=%9llu %-4s med=%.5fs iqr=%.5fs reps=%d\n",
               regime, param, g->V, (unsigned long long)g->E, alg_name, med, iqr, reps);
    }
}

static void run_scaling_csr(const char *out_path) {
    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", out_path);
        exit(1);
    }
    fprintf(fp, "regime,param,V,E,algorithm,reps,median_sec,iqr_sec,min_sec,max_sec,"
                "edges_scanned,num_levels,struct_bytes,checksum\n");

    const double sparse_ds[] = {4.0, 16.0};
    const uint32_t sparse_vs[] = {1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000};

    printf("=== CSR Scaling: Sparse DAGs ===\n");
    for (size_t di = 0; di < 2; di++) {
        double d = sparse_ds[di];
        for (size_t vi = 0; vi < sizeof(sparse_vs) / sizeof(sparse_vs[0]); vi++) {
            uint32_t V = sparse_vs[vi];
            double p = edge_probability(V, 1, d);
            uint64_t seed = 20260601ULL + (uint64_t)V * 17ULL + (uint64_t)(d * 100.0);
            GraphCSR g;
            sample_dag_csr(V, p, seed, NULL, NULL, &g);
            uint32_t *order = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            uint32_t *level = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            bench_csr_pair(fp, "sparse", d, &g, order, level);
            free(level);
            free(order);
            free_csr(&g);
        }
    }

    const double dense_ps[] = {0.05, 0.25, 0.50};
    const uint32_t dense_vs[] = {250, 500, 1000, 2000, 4000, 8000};

    printf("=== CSR Scaling: Dense DAGs ===\n");
    for (size_t pi = 0; pi < 3; pi++) {
        double p = dense_ps[pi];
        for (size_t vi = 0; vi < sizeof(dense_vs) / sizeof(dense_vs[0]); vi++) {
            uint32_t V = dense_vs[vi];
            uint64_t seed = 20260701ULL + (uint64_t)V * 31ULL + (uint64_t)(p * 1000.0);
            GraphCSR g;
            sample_dag_csr(V, p, seed, NULL, NULL, &g);
            uint32_t *order = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            uint32_t *level = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            bench_csr_pair(fp, "dense", p, &g, order, level);
            free(level);
            free(order);
            free_csr(&g);
        }
    }

    fclose(fp);
}

/* --------------------------------------------------------------------------
 * Mode 3: Isolated-Process Storage Comparison (CSR vs Linked Adjacency List)
 * -------------------------------------------------------------------------- */
static void run_storage_point(const char *regime, double param, uint32_t V,
                              const char *rep_type, const char *out_path) {
    int is_sparse = (strcmp(regime, "sparse") == 0);
    double p = edge_probability(V, is_sparse, param);
    uint64_t seed = 20260801ULL + (uint64_t)V * 23ULL + (uint64_t)(param * 1000.0);

    FILE *check = fopen(out_path, "r");
    int write_header = 0;
    if (!check) {
        write_header = 1;
    } else {
        fseek(check, 0, SEEK_END);
        if (ftell(check) == 0) write_header = 1;
        fclose(check);
    }

    FILE *fp = fopen(out_path, "a");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", out_path);
        exit(1);
    }
    if (write_header) {
        fprintf(fp, "regime,param,V,E,representation,algorithm,reps,median_sec,iqr_sec,"
                    "struct_bytes,peak_rss_mb,checksum\n");
    }

    uint32_t *order = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
    uint32_t *level = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));

    if (strcmp(rep_type, "csr") == 0) {
        GraphCSR g;
        sample_dag_csr(V, p, seed, NULL, NULL, &g);
        size_t sbytes = csr_bytes(&g);
        int reps = (g.E > 2000000ULL) ? 5 : 7;

        for (int alg = 0; alg < 2; alg++) {
            const char *an = (alg == 0) ? "kahn" : "dfs";
            for (int w = 0; w < 2; w++) {
                TopoResult wr = (alg == 0) ? kahn_csr(&g, order, level) : dfs_csr(&g, order, NULL, NULL);
                CHECKSUM_SINK ^= wr.checksum;
            }
            double times[7];
            TopoResult last;
            memset(&last, 0, sizeof(last));
            for (int r = 0; r < reps; r++) {
                double s = get_time_sec();
                last = (alg == 0) ? kahn_csr(&g, order, level) : dfs_csr(&g, order, NULL, NULL);
                double e = get_time_sec();
                times[r] = e - s;
                CHECKSUM_SINK ^= last.checksum;
            }
            double med, iqr, tmin, tmax;
            summarize_times(times, reps, &med, &iqr, &tmin, &tmax);
            double rss_mb = get_peak_rss_mb();
            fprintf(fp, "%s,%.4f,%u,%llu,csr,%s,%d,%.9f,%.9f,%zu,%.3f,%llu\n",
                    regime, param, g.V, (unsigned long long)g.E, an, reps,
                    med, iqr, sbytes, rss_mb, (unsigned long long)last.checksum);
            printf("  [storage csr    ] %-6s V=%7u E=%9llu %-4s med=%.5fs struct=%.2fMB rss=%.2fMB\n",
                   regime, g.V, (unsigned long long)g.E, an, med,
                   (double)sbytes / (1024.0 * 1024.0), rss_mb);
        }
        free_csr(&g);
    } else if (strcmp(rep_type, "adjlist") == 0) {
        GraphAdjList g;
        sample_dag_adjlist(V, p, seed, &g);
        size_t sbytes = adjlist_bytes(&g);
        int reps = (g.E > 2000000ULL) ? 5 : 7;

        for (int alg = 0; alg < 2; alg++) {
            const char *an = (alg == 0) ? "kahn" : "dfs";
            for (int w = 0; w < 2; w++) {
                TopoResult wr = (alg == 0) ? kahn_adjlist(&g, order, level) : dfs_adjlist(&g, order);
                CHECKSUM_SINK ^= wr.checksum;
            }
            double times[7];
            TopoResult last;
            memset(&last, 0, sizeof(last));
            for (int r = 0; r < reps; r++) {
                double s = get_time_sec();
                last = (alg == 0) ? kahn_adjlist(&g, order, level) : dfs_adjlist(&g, order);
                double e = get_time_sec();
                times[r] = e - s;
                CHECKSUM_SINK ^= last.checksum;
            }
            double med, iqr, tmin, tmax;
            summarize_times(times, reps, &med, &iqr, &tmin, &tmax);
            double rss_mb = get_peak_rss_mb();
            fprintf(fp, "%s,%.4f,%u,%llu,adjlist,%s,%d,%.9f,%.9f,%zu,%.3f,%llu\n",
                    regime, param, g.V, (unsigned long long)g.E, an, reps,
                    med, iqr, sbytes, rss_mb, (unsigned long long)last.checksum);
            printf("  [storage adjlist] %-6s V=%7u E=%9llu %-4s med=%.5fs struct=%.2fMB rss=%.2fMB\n",
                   regime, g.V, (unsigned long long)g.E, an, med,
                   (double)sbytes / (1024.0 * 1024.0), rss_mb);
        }
        free_adjlist(&g);
    } else {
        fprintf(stderr, "FATAL: unknown representation '%s'\n", rep_type);
        exit(1);
    }

    free(level);
    free(order);
    fclose(fp);
}

/* --------------------------------------------------------------------------
 * Mode 4: Cycle Injection & Detection Benchmarks (V=200k, d=8, 15 seeds)
 * -------------------------------------------------------------------------- */
static void run_cycles(const char *out_path) {
    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", out_path);
        exit(1);
    }
    fprintf(fp, "experiment,placement,k_cycles,seed,V,E,algorithm,runtime_sec,"
                "has_cycle,processed,edges_scanned,witness_len\n");

    const uint32_t V = 200000;
    const double d = 8.0;
    const double p = edge_probability(V, 1, d);
    const uint32_t nseeds = 15;

    uint32_t *order = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
    uint32_t *level = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
    uint32_t *witness = (uint32_t *)xmalloc(((size_t)V + 1U) * sizeof(uint32_t));

    /* Warm-up on a separate throwaway graph */
    {
        GraphCSR wg;
        uint32_t *wperm = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
        sample_dag_csr(V, p, 999999ULL, wperm, NULL, &wg);
        kahn_csr(&wg, order, level);
        dfs_csr(&wg, order, witness, NULL);
        free(wperm);
        free_csr(&wg);
    }

    /* Count sweep: k in {0, 1, 5, 25, 100, 500} */
    const uint32_t ks[] = {0, 1, 5, 25, 100, 500};
    printf("=== Cycle Count Sweep (V=%u, d=%.0f, %u seeds) ===\n", V, d, nseeds);
    for (uint32_t si = 0; si < nseeds; si++) {
        uint64_t seed = 20260900ULL + (uint64_t)si * 1009ULL;
        uint32_t *perm = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
        GraphCSR base;
        sample_dag_csr(V, p, seed, perm, NULL, &base);

        for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
            uint32_t k = ks[ki];
            GraphCSR g;
            uint32_t added = inject_cycles_csr(&base, perm, k, "any", seed + 5000ULL + k, &g);

            double t0 = get_time_sec();
            TopoResult rk = kahn_csr(&g, order, level);
            double tk = get_time_sec() - t0;
            CHECKSUM_SINK ^= rk.checksum;

            if (added > 0 && !rk.has_cycle) {
                fprintf(stderr, "FATAL: kahn missed cycle (k=%u, seed=%llu)\n", k, (unsigned long long)seed);
                exit(1);
            }
            fprintf(fp, "count_sweep,any,%u,%llu,%u,%llu,kahn,%.9f,%d,%u,%llu,0\n",
                    added, (unsigned long long)seed, g.V, (unsigned long long)g.E,
                    tk, rk.has_cycle, rk.processed, (unsigned long long)rk.edges_scanned);

            uint32_t wlen = 0;
            double d0 = get_time_sec();
            TopoResult rd = dfs_csr(&g, order, witness, &wlen);
            double td = get_time_sec() - d0;
            CHECKSUM_SINK ^= rd.checksum;

            if (added > 0 && (!rd.has_cycle || !validate_witness_cycle_csr(&g, witness, wlen))) {
                fprintf(stderr, "FATAL: dfs missed/invalid witness (k=%u, seed=%llu)\n", k, (unsigned long long)seed);
                exit(1);
            }
            fprintf(fp, "count_sweep,any,%u,%llu,%u,%llu,dfs,%.9f,%d,%u,%llu,%u\n",
                    added, (unsigned long long)seed, g.V, (unsigned long long)g.E,
                    td, rd.has_cycle, rd.processed, (unsigned long long)rd.edges_scanned, wlen);

            free_csr(&g);
        }

        free(perm);
        free_csr(&base);
        fflush(fp);
    }

    /* Placement sweep: k = 1 cycle in early / middle / late rank bands */
    const char *placements[] = {"early", "middle", "late"};
    printf("=== Cycle Placement Sweep (V=%u, d=%.0f, k=1, %u seeds) ===\n", V, d, nseeds);
    for (uint32_t si = 0; si < nseeds; si++) {
        uint64_t seed = 20261000ULL + (uint64_t)si * 1013ULL;
        uint32_t *perm = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
        GraphCSR base;
        sample_dag_csr(V, p, seed, perm, NULL, &base);

        for (size_t pi = 0; pi < 3; pi++) {
            GraphCSR g;
            uint32_t added = inject_cycles_csr(&base, perm, 1, placements[pi], seed + 9000ULL + pi, &g);
            if (added != 1) {
                free_csr(&g);
                continue;
            }

            double t0 = get_time_sec();
            TopoResult rk = kahn_csr(&g, order, level);
            double tk = get_time_sec() - t0;
            CHECKSUM_SINK ^= rk.checksum;
            if (!rk.has_cycle) {
                fprintf(stderr, "FATAL: kahn missed placed cycle (%s)\n", placements[pi]);
                exit(1);
            }
            fprintf(fp, "placement_sweep,%s,1,%llu,%u,%llu,kahn,%.9f,%d,%u,%llu,0\n",
                    placements[pi], (unsigned long long)seed, g.V, (unsigned long long)g.E,
                    tk, rk.has_cycle, rk.processed, (unsigned long long)rk.edges_scanned);

            uint32_t wlen = 0;
            double d0 = get_time_sec();
            TopoResult rd = dfs_csr(&g, order, witness, &wlen);
            double td = get_time_sec() - d0;
            CHECKSUM_SINK ^= rd.checksum;
            if (!rd.has_cycle || !validate_witness_cycle_csr(&g, witness, wlen)) {
                fprintf(stderr, "FATAL: dfs missed/invalid placed witness (%s)\n", placements[pi]);
                exit(1);
            }
            fprintf(fp, "placement_sweep,%s,1,%llu,%u,%llu,dfs,%.9f,%d,%u,%llu,%u\n",
                    placements[pi], (unsigned long long)seed, g.V, (unsigned long long)g.E,
                    td, rd.has_cycle, rd.processed, (unsigned long long)rd.edges_scanned, wlen);

            free_csr(&g);
        }

        free(perm);
        free_csr(&base);
        fflush(fp);
    }

    free(witness);
    free(level);
    free(order);
    fclose(fp);
    printf("=== Cycle detection benchmarks complete: %s ===\n", out_path);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: graph_bench <example|scaling_csr|storage_point|cycles> ...\n");
        return 1;
    }
    if (strcmp(argv[1], "example") == 0) {
        run_example();
    } else if (strcmp(argv[1], "scaling_csr") == 0) {
        if (argc != 3) { fprintf(stderr, "Usage: graph_bench scaling_csr <out_csv>\n"); return 1; }
        run_scaling_csr(argv[2]);
    } else if (strcmp(argv[1], "storage_point") == 0) {
        if (argc != 7) {
            fprintf(stderr, "Usage: graph_bench storage_point <regime> <param> <V> <csr|adjlist> <out_csv>\n");
            return 1;
        }
        run_storage_point(argv[2], atof(argv[3]), (uint32_t)strtoul(argv[4], NULL, 10), argv[5], argv[6]);
    } else if (strcmp(argv[1], "cycles") == 0) {
        if (argc != 3) { fprintf(stderr, "Usage: graph_bench cycles <out_csv>\n"); return 1; }
        run_cycles(argv[2]);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}
