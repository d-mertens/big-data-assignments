#include "topo_algorithms.h"

static void fail(const char *msg) {
    fprintf(stderr, "VERIFICATION FAILED: %s\n", msg);
    exit(1);
}

int main(void) {
    int checks = 0;
    const uint32_t sizes[] = {1, 2, 10, 100, 1000, 5000};
    const size_t nsizes = sizeof(sizes) / sizeof(sizes[0]);

    /* 1. Acyclic DAG checks across sparse & dense densities, CSR & AdjList */
    for (int mode = 0; mode < 2; mode++) {
        int is_sparse = (mode == 0);
        double param = is_sparse ? 4.0 : 0.25;
        for (size_t s = 0; s < nsizes; s++) {
            uint32_t V = sizes[s];
            uint64_t seed = 20260501ULL + (uint64_t)V * 13ULL + (uint64_t)mode * 97ULL;
            double p = edge_probability(V, is_sparse, param);

            GraphCSR csr;
            uint32_t *perm = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            sample_dag_csr(V, p, seed, perm, NULL, &csr);

            GraphAdjList al;
            adjlist_from_csr(&csr, &al);

            uint32_t *order = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
            uint32_t *level = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));

            TopoResult r1 = kahn_csr(&csr, order, level);
            if (r1.has_cycle || r1.processed != V || !validate_topo_order_csr(&csr, order)) {
                fail("kahn_csr failed on acyclic DAG");
            }
            checks++;

            TopoResult r2 = dfs_csr(&csr, order, NULL, NULL);
            if (r2.has_cycle || r2.processed != V || !validate_topo_order_csr(&csr, order)) {
                fail("dfs_csr failed on acyclic DAG");
            }
            checks++;

            TopoResult r3 = kahn_adjlist(&al, order, level);
            if (r3.has_cycle || r3.processed != V || !validate_topo_order_csr(&csr, order)) {
                fail("kahn_adjlist failed on acyclic DAG");
            }
            checks++;

            TopoResult r4 = dfs_adjlist(&al, order);
            if (r4.has_cycle || r4.processed != V || !validate_topo_order_csr(&csr, order)) {
                fail("dfs_adjlist failed on acyclic DAG");
            }
            checks++;

            /* 2. Cycle injection checks for V >= 10 */
            if (V >= 10) {
                const uint32_t ks[] = {1, 3, 10};
                for (size_t ki = 0; ki < 3; ki++) {
                    GraphCSR cyc;
                    uint32_t added = inject_cycles_csr(&csr, perm, ks[ki], "any", seed + 777ULL + ki, &cyc);
                    if (added == 0) {
                        fail("inject_cycles_csr failed to inject any cycle");
                    }
                    GraphAdjList cyc_al;
                    adjlist_from_csr(&cyc, &cyc_al);

                    uint32_t *witness = (uint32_t *)xmalloc(((size_t)V + 1U) * sizeof(uint32_t));
                    uint32_t wlen = 0;

                    TopoResult c1 = kahn_csr(&cyc, order, level);
                    if (!c1.has_cycle || c1.processed >= V) {
                        fail("kahn_csr missed injected cycle");
                    }
                    checks++;

                    TopoResult c2 = dfs_csr(&cyc, order, witness, &wlen);
                    if (!c2.has_cycle || !validate_witness_cycle_csr(&cyc, witness, wlen)) {
                        fail("dfs_csr missed injected cycle or returned invalid witness");
                    }
                    checks++;

                    TopoResult c3 = kahn_adjlist(&cyc_al, order, level);
                    if (!c3.has_cycle) {
                        fail("kahn_adjlist missed injected cycle");
                    }
                    checks++;

                    TopoResult c4 = dfs_adjlist(&cyc_al, order);
                    if (!c4.has_cycle) {
                        fail("dfs_adjlist missed injected cycle");
                    }
                    checks++;

                    free(witness);
                    free_adjlist(&cyc_al);
                    free_csr(&cyc);
                }
            }

            free(level);
            free(order);
            free(perm);
            free_adjlist(&al);
            free_csr(&csr);
        }
    }

    /* 3. Self-loop and 2-node cycle edge cases */
    {
        DirectedEdge self_e[1] = {{0, 0}};
        GraphCSR g;
        build_csr_from_edges(1, 1, self_e, &g);
        uint32_t w[4], wl = 0;
        if (!kahn_csr(&g, NULL, NULL).has_cycle) fail("kahn missed self-loop");
        TopoResult dr = dfs_csr(&g, NULL, w, &wl);
        if (!dr.has_cycle || !validate_witness_cycle_csr(&g, w, wl)) fail("dfs missed self-loop");
        free_csr(&g);
        checks += 2;

        DirectedEdge two_e[2] = {{0, 1}, {1, 0}};
        build_csr_from_edges(2, 2, two_e, &g);
        if (!kahn_csr(&g, NULL, NULL).has_cycle) fail("kahn missed 2-node cycle");
        dr = dfs_csr(&g, NULL, w, &wl);
        if (!dr.has_cycle || !validate_witness_cycle_csr(&g, w, wl)) fail("dfs missed 2-node cycle");
        free_csr(&g);
        checks += 2;
    }

    /* 4. Concrete 8-task ETL scheduling DAG (acyclic & cyclic with T7->T2) */
    {
        DirectedEdge etl_edges[10] = {
            {0, 1}, {0, 2}, {1, 3}, {2, 3}, {2, 4},
            {3, 5}, {4, 5}, {4, 6}, {5, 7}, {6, 7}
        };
        GraphCSR g;
        build_csr_from_edges(8, 10, etl_edges, &g);
        uint32_t order[8], level[8];
        TopoResult r = kahn_csr(&g, order, level);
        if (r.has_cycle || r.num_levels != 5 || !validate_topo_order_csr(&g, order)) {
            fail("8-task ETL DAG failed acyclic check");
        }
        free_csr(&g);
        checks++;

        DirectedEdge etl_cyc[11] = {
            {0, 1}, {0, 2}, {1, 3}, {2, 3}, {2, 4},
            {3, 5}, {4, 5}, {4, 6}, {5, 7}, {6, 7}, {7, 2}
        };
        build_csr_from_edges(8, 11, etl_cyc, &g);
        uint32_t w[10], wl = 0;
        r = kahn_csr(&g, order, level);
        TopoResult dr = dfs_csr(&g, order, w, &wl);
        if (!r.has_cycle || r.processed != 2) fail("8-task cyclic ETL failed Kahn check");
        if (!dr.has_cycle || !validate_witness_cycle_csr(&g, w, wl)) fail("8-task cyclic ETL failed DFS witness check");
        free_csr(&g);
        checks += 2;
    }

    printf("VERIFICATION PASSED: %d checks succeeded.\n", checks);
    return 0;
}
