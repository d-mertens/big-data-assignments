#ifndef TOPO_ALGORITHMS_H
#define TOPO_ALGORITHMS_H

#include "graph_common.h"

static inline uint64_t hash_order(const uint32_t *arr, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    uint32_t step = (len > 4096U) ? (len / 4096U) : 1U;
    for (uint32_t i = 0; i < len; i += step) {
        h ^= ((uint64_t)arr[i] * 31ULL + (uint64_t)i);
        h = (h << 5) | (h >> 59);
    }
    if (len > 0) {
        h ^= (uint64_t)arr[0] * 17ULL + (uint64_t)arr[len - 1] * 29ULL;
    }
    return h;
}

/* --------------------------------------------------------------------------
 * Kahn's Algorithm (BFS in-degree peeling) — CSR
 *   Computes in-degrees from bare outgoing edges, emits topological order,
 *   and tracks critical-path parallel stage level[v].
 * -------------------------------------------------------------------------- */
static inline TopoResult kahn_csr(const GraphCSR *g, uint32_t *order_out, uint32_t *level_out) {
    uint32_t V = g->V;
    uint64_t E = g->E;
    uint32_t *in_deg = (uint32_t *)xcalloc(V, sizeof(uint32_t));
    uint32_t *queue = (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t));
    uint32_t *level = level_out ? level_out : (uint32_t *)xcalloc(V, sizeof(uint32_t));
    if (level_out) {
        memset(level_out, 0, (size_t)V * sizeof(uint32_t));
    }

    uint64_t edges_scanned = 0;
    for (uint64_t ei = 0; ei < E; ei++) {
        in_deg[g->col_idx[ei]]++;
        edges_scanned++;
    }

    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    for (uint32_t u = 0; u < V; u++) {
        if (in_deg[u] == 0) {
            queue[q_tail++] = u;
        }
    }

    uint32_t processed = 0;
    uint32_t max_level = 0;
    while (q_head < q_tail) {
        uint32_t u = queue[q_head++];
        if (order_out) {
            order_out[processed] = u;
        }
        processed++;
        uint32_t lu = level[u];
        if (lu > max_level) {
            max_level = lu;
        }

        uint64_t start = g->row_ptr[u];
        uint64_t end = g->row_ptr[u + 1];
        for (uint64_t ei = start; ei < end; ei++) {
            uint32_t v = g->col_idx[ei];
            edges_scanned++;
            if (lu + 1U > level[v]) {
                level[v] = lu + 1U;
            }
            if (--in_deg[v] == 0) {
                queue[q_tail++] = v;
            }
        }
    }

    TopoResult res;
    res.has_cycle = (processed < V) ? 1 : 0;
    res.processed = processed;
    res.edges_scanned = edges_scanned;
    res.num_levels = (V > 0 && !res.has_cycle) ? (max_level + 1U) : 0U;
    res.witness_len = 0;
    res.checksum = order_out ? hash_order(order_out, processed) : hash_order(queue, processed);

    if (!level_out) {
        free(level);
    }
    free(queue);
    free(in_deg);
    return res;
}

/* --------------------------------------------------------------------------
 * Iterative Three-Color DFS (WHITE=0, GRAY=1, BLACK=2) — CSR
 *   Terminates on the first back-edge (GRAY neighbor) and optionally
 *   reconstructs the witness cycle: [v, ..., u, v].
 * -------------------------------------------------------------------------- */
static inline TopoResult dfs_csr(const GraphCSR *g, uint32_t *order_out,
                                 uint32_t *witness_out, uint32_t *witness_len_out) {
    uint32_t V = g->V;
    uint8_t *color = (uint8_t *)xcalloc(V, sizeof(uint8_t));
    uint32_t *stack_u = (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t));
    uint64_t *stack_ei = (uint64_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint64_t));
    uint32_t *parent = witness_out ? (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t)) : NULL;

    uint32_t write_pos = V;
    uint32_t processed = 0;
    uint64_t edges_scanned = 0;
    int has_cycle = 0;
    uint32_t witness_len = 0;

    for (uint32_t s = 0; s < V && !has_cycle; s++) {
        if (color[s] != 0) {
            continue;
        }
        uint32_t sp = 0;
        color[s] = 1;
        processed++;
        if (parent) {
            parent[s] = s;
        }
        stack_u[sp] = s;
        stack_ei[sp] = g->row_ptr[s];
        sp++;

        while (sp > 0) {
            uint32_t top = sp - 1;
            uint32_t u = stack_u[top];
            uint64_t ei = stack_ei[top];
            uint64_t end = g->row_ptr[u + 1];

            if (ei < end) {
                uint32_t v = g->col_idx[ei];
                stack_ei[top] = ei + 1;
                edges_scanned++;

                uint8_t cv = color[v];
                if (cv == 1) {
                    has_cycle = 1;
                    if (witness_out && parent) {
                        /* Reconstruct v -> ... -> u -> v using parent[] */
                        uint32_t cur = u;
                        uint32_t len = 0;
                        witness_out[len++] = v;
                        while (cur != v && len < V) {
                            witness_out[len++] = cur;
                            cur = parent[cur];
                        }
                        /* Reverse middle segment so order is forward along edges */
                        for (uint32_t l = 1, r = len - 1; l < r; l++, r--) {
                            uint32_t tmp = witness_out[l];
                            witness_out[l] = witness_out[r];
                            witness_out[r] = tmp;
                        }
                        witness_out[len++] = v;
                        witness_len = len;
                    }
                    break;
                } else if (cv == 0) {
                    color[v] = 1;
                    processed++;
                    if (parent) {
                        parent[v] = u;
                    }
                    stack_u[sp] = v;
                    stack_ei[sp] = g->row_ptr[v];
                    sp++;
                }
            } else {
                color[u] = 2;
                sp--;
                if (order_out) {
                    order_out[--write_pos] = u;
                }
            }
        }
    }

    if (witness_len_out) {
        *witness_len_out = witness_len;
    }

    TopoResult res;
    res.has_cycle = has_cycle;
    res.processed = processed;
    res.edges_scanned = edges_scanned;
    res.num_levels = 0;
    res.witness_len = witness_len;
    if (has_cycle) {
        res.checksum = witness_out ? hash_order(witness_out, witness_len) : (uint64_t)processed ^ edges_scanned;
    } else {
        res.checksum = order_out ? hash_order(order_out, V) : (uint64_t)processed ^ edges_scanned;
    }

    free(parent);
    free(stack_ei);
    free(stack_u);
    free(color);
    return res;
}

/* --------------------------------------------------------------------------
 * Kahn's Algorithm — Linked Adjacency List
 * -------------------------------------------------------------------------- */
static inline TopoResult kahn_adjlist(const GraphAdjList *g, uint32_t *order_out, uint32_t *level_out) {
    uint32_t V = g->V;
    uint32_t *in_deg = (uint32_t *)xcalloc(V, sizeof(uint32_t));
    uint32_t *queue = (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t));
    uint32_t *level = level_out ? level_out : (uint32_t *)xcalloc(V, sizeof(uint32_t));
    if (level_out) {
        memset(level_out, 0, (size_t)V * sizeof(uint32_t));
    }

    uint64_t edges_scanned = 0;
    for (uint32_t u = 0; u < V; u++) {
        for (EdgeNode *e = g->head[u]; e != NULL; e = e->next) {
            in_deg[e->to]++;
            edges_scanned++;
        }
    }

    uint32_t q_head = 0;
    uint32_t q_tail = 0;
    for (uint32_t u = 0; u < V; u++) {
        if (in_deg[u] == 0) {
            queue[q_tail++] = u;
        }
    }

    uint32_t processed = 0;
    uint32_t max_level = 0;
    while (q_head < q_tail) {
        uint32_t u = queue[q_head++];
        if (order_out) {
            order_out[processed] = u;
        }
        processed++;
        uint32_t lu = level[u];
        if (lu > max_level) {
            max_level = lu;
        }

        for (EdgeNode *e = g->head[u]; e != NULL; e = e->next) {
            uint32_t v = e->to;
            edges_scanned++;
            if (lu + 1U > level[v]) {
                level[v] = lu + 1U;
            }
            if (--in_deg[v] == 0) {
                queue[q_tail++] = v;
            }
        }
    }

    TopoResult res;
    res.has_cycle = (processed < V) ? 1 : 0;
    res.processed = processed;
    res.edges_scanned = edges_scanned;
    res.num_levels = (V > 0 && !res.has_cycle) ? (max_level + 1U) : 0U;
    res.witness_len = 0;
    res.checksum = order_out ? hash_order(order_out, processed) : hash_order(queue, processed);

    if (!level_out) {
        free(level);
    }
    free(queue);
    free(in_deg);
    return res;
}

/* --------------------------------------------------------------------------
 * Iterative Three-Color DFS — Linked Adjacency List
 * -------------------------------------------------------------------------- */
static inline TopoResult dfs_adjlist(const GraphAdjList *g, uint32_t *order_out) {
    uint32_t V = g->V;
    uint8_t *color = (uint8_t *)xcalloc(V, sizeof(uint8_t));
    uint32_t *stack_u = (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t));
    EdgeNode **stack_it = (EdgeNode **)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(EdgeNode *));

    uint32_t write_pos = V;
    uint32_t processed = 0;
    uint64_t edges_scanned = 0;
    int has_cycle = 0;

    for (uint32_t s = 0; s < V && !has_cycle; s++) {
        if (color[s] != 0) {
            continue;
        }
        uint32_t sp = 0;
        color[s] = 1;
        processed++;
        stack_u[sp] = s;
        stack_it[sp] = g->head[s];
        sp++;

        while (sp > 0) {
            uint32_t top = sp - 1;
            uint32_t u = stack_u[top];
            EdgeNode *e = stack_it[top];

            if (e != NULL) {
                uint32_t v = e->to;
                stack_it[top] = e->next;
                edges_scanned++;

                uint8_t cv = color[v];
                if (cv == 1) {
                    has_cycle = 1;
                    break;
                } else if (cv == 0) {
                    color[v] = 1;
                    processed++;
                    stack_u[sp] = v;
                    stack_it[sp] = g->head[v];
                    sp++;
                }
            } else {
                color[u] = 2;
                sp--;
                if (order_out) {
                    order_out[--write_pos] = u;
                }
            }
        }
    }

    TopoResult res;
    res.has_cycle = has_cycle;
    res.processed = processed;
    res.edges_scanned = edges_scanned;
    res.num_levels = 0;
    res.witness_len = 0;
    res.checksum = (!has_cycle && order_out) ? hash_order(order_out, V) : ((uint64_t)processed ^ edges_scanned);

    free(stack_it);
    free(stack_u);
    free(color);
    return res;
}

/* --------------------------------------------------------------------------
 * Validators (always run outside timed windows)
 * -------------------------------------------------------------------------- */
static inline int validate_topo_order_csr(const GraphCSR *g, const uint32_t *order) {
    uint32_t V = g->V;
    uint32_t *pos = (uint32_t *)xmalloc((V > 0 ? (size_t)V : 1U) * sizeof(uint32_t));
    uint8_t *seen = (uint8_t *)xcalloc(V, sizeof(uint8_t));
    int ok = 1;

    for (uint32_t i = 0; i < V; i++) {
        uint32_t u = order[i];
        if (u >= V || seen[u]) {
            ok = 0;
            break;
        }
        seen[u] = 1;
        pos[u] = i;
    }

    if (ok) {
        for (uint32_t u = 0; u < V && ok; u++) {
            for (uint64_t ei = g->row_ptr[u]; ei < g->row_ptr[u + 1]; ei++) {
                uint32_t v = g->col_idx[ei];
                if (pos[u] >= pos[v]) {
                    ok = 0;
                    break;
                }
            }
        }
    }

    free(seen);
    free(pos);
    return ok;
}

static inline int validate_witness_cycle_csr(const GraphCSR *g, const uint32_t *witness, uint32_t len) {
    if (len < 2 || witness[0] != witness[len - 1]) {
        return 0;
    }
    for (uint32_t i = 0; i < len - 1; i++) {
        uint32_t u = witness[i];
        uint32_t v = witness[i + 1];
        if (u >= g->V || v >= g->V) {
            return 0;
        }
        int found = 0;
        for (uint64_t ei = g->row_ptr[u]; ei < g->row_ptr[u + 1]; ei++) {
            if (g->col_idx[ei] == v) {
                found = 1;
                break;
            }
        }
        if (!found) {
            return 0;
        }
    }
    return 1;
}

#endif /* TOPO_ALGORITHMS_H */
