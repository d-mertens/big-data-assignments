#ifndef GRAPH_COMMON_H
#define GRAPH_COMMON_H

#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

/* --------------------------------------------------------------------------
 * Timing & Memory Helpers
 * -------------------------------------------------------------------------- */

static inline double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double get_peak_rss_mb(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return -1.0;
    }
#ifdef __APPLE__
    return (double)usage.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)usage.ru_maxrss / 1024.0;
#endif
}

/* --------------------------------------------------------------------------
 * Deterministic PRNG (splitmix64)
 * -------------------------------------------------------------------------- */

static inline uint64_t rng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double rng_double(uint64_t *state) {
    /* Strictly in [0, 1) with 53-bit precision */
    return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void *xmalloc(size_t bytes) {
    if (bytes == 0) {
        bytes = 1;
    }
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "FATAL: malloc(%zu) failed\n", bytes);
        exit(2);
    }
    return p;
}

static inline void *xcalloc(size_t count, size_t size) {
    if (count == 0) {
        count = 1;
    }
    void *p = calloc(count, size);
    if (!p) {
        fprintf(stderr, "FATAL: calloc(%zu, %zu) failed\n", count, size);
        exit(2);
    }
    return p;
}

/* --------------------------------------------------------------------------
 * Graph Representations: CSR and Linked Adjacency List
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t V;
    uint64_t E;
    uint64_t *row_ptr; /* length V + 1 */
    uint32_t *col_idx; /* length E */
} GraphCSR;

typedef struct EdgeNode {
    uint32_t to;
    struct EdgeNode *next;
} EdgeNode;

typedef struct {
    uint32_t V;
    uint64_t E;
    EdgeNode **head; /* length V */
} GraphAdjList;

typedef struct {
    uint32_t u;
    uint32_t v;
} DirectedEdge;

typedef struct {
    int has_cycle;
    uint32_t processed;     /* Kahn: placed vertices; DFS: colored/discovered vertices */
    uint64_t edges_scanned; /* exact edge relaxations / traversals */
    uint32_t num_levels;    /* Kahn: critical-path stages when acyclic */
    uint32_t witness_len;   /* DFS: length of reconstructed cycle when cyclic */
    uint64_t checksum;      /* anti-DCE sink value */
} TopoResult;

static inline size_t csr_bytes(const GraphCSR *g) {
    return ((size_t)g->V + 1U) * sizeof(uint64_t) + (size_t)g->E * sizeof(uint32_t);
}

static inline size_t adjlist_bytes(const GraphAdjList *g) {
    return (size_t)g->V * sizeof(EdgeNode *) + (size_t)g->E * sizeof(EdgeNode);
}

static inline void free_csr(GraphCSR *g) {
    free(g->row_ptr);
    free(g->col_idx);
    g->row_ptr = NULL;
    g->col_idx = NULL;
    g->V = 0;
    g->E = 0;
}

static inline void free_adjlist(GraphAdjList *g) {
    if (g->head) {
        for (uint32_t u = 0; u < g->V; u++) {
            EdgeNode *cur = g->head[u];
            while (cur) {
                EdgeNode *next = cur->next;
                free(cur);
                cur = next;
            }
        }
        free(g->head);
        g->head = NULL;
    }
    g->V = 0;
    g->E = 0;
}

/* --------------------------------------------------------------------------
 * Permutation & Probability Helpers
 * -------------------------------------------------------------------------- */

static inline void build_random_perm(uint32_t V, uint64_t seed, uint32_t *perm, uint32_t *inv_perm) {
    uint64_t st = seed;
    for (uint32_t i = 0; i < V; i++) {
        perm[i] = i;
    }
    for (uint32_t i = V - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(rng_next(&st) % ((uint64_t)i + 1ULL));
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    if (inv_perm) {
        for (uint32_t i = 0; i < V; i++) {
            inv_perm[perm[i]] = i;
        }
    }
}

static inline double edge_probability(uint32_t V, int is_sparse, double param) {
    if (V <= 1) {
        return 0.0;
    }
    if (is_sparse) {
        /* E[total edges] = p * V*(V-1)/2 = param * V  =>  p = 2*param / (V-1) */
        double p = (2.0 * param) / (double)(V - 1U);
        return (p > 1.0) ? 1.0 : p;
    }
    if (param < 0.0) {
        return 0.0;
    }
    if (param > 1.0) {
        return 1.0;
    }
    return param;
}

/* --------------------------------------------------------------------------
 * Streaming Two-Pass Random DAG Builders (Zero Temporary Edge List)
 *   For every rank pair 0 <= i < j < V, emits edge (perm[i] -> perm[j]) with
 *   probability p. Because the PRNG seed is deterministic, pass 1 counts
 *   out-degrees and pass 2 writes col_idx directly.
 * -------------------------------------------------------------------------- */

static inline void sample_dag_csr(uint32_t V, double p, uint64_t seed,
                                  uint32_t *perm_out, uint32_t *inv_perm_out,
                                  GraphCSR *out) {
    uint32_t *perm = perm_out ? perm_out : (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
    build_random_perm(V, seed ^ 0xA5A5A5A5A5A5A5A5ULL, perm, inv_perm_out);

    uint64_t *deg = (uint64_t *)xcalloc((size_t)V + 1U, sizeof(uint64_t));
    uint64_t total_edges = 0;
    double inv_log_q = (p > 0.0 && p < 0.5) ? (1.0 / log(1.0 - p)) : 0.0;

    /* Pass 1: count out-degrees */
    if (p > 0.0 && V > 1) {
        uint64_t st = seed;
        for (uint32_t i = 0; i < V - 1; i++) {
            uint32_t u = perm[i];
            uint32_t j = i + 1;
            if (p < 0.5) {
                while (j < V) {
                    double r = rng_double(&st);
                    double skip_d = floor(log(1.0 - r) * inv_log_q);
                    if (skip_d >= (double)(V - j)) {
                        break;
                    }
                    j += (uint32_t)skip_d;
                    deg[u]++;
                    total_edges++;
                    j++;
                }
            } else {
                for (; j < V; j++) {
                    if (rng_double(&st) < p) {
                        deg[u]++;
                        total_edges++;
                    }
                }
            }
        }
    }

    uint64_t *row_ptr = (uint64_t *)xmalloc(((size_t)V + 1U) * sizeof(uint64_t));
    uint64_t *cursor = (uint64_t *)xmalloc((size_t)V * sizeof(uint64_t));
    row_ptr[0] = 0;
    for (uint32_t u = 0; u < V; u++) {
        cursor[u] = row_ptr[u];
        row_ptr[u + 1] = row_ptr[u] + deg[u];
    }
    free(deg);

    uint32_t *col_idx = (uint32_t *)xmalloc(((size_t)total_edges > 0 ? (size_t)total_edges : 1U) * sizeof(uint32_t));

    /* Pass 2: replay exact same PRNG sequence to populate col_idx */
    if (p > 0.0 && V > 1) {
        uint64_t st = seed;
        for (uint32_t i = 0; i < V - 1; i++) {
            uint32_t u = perm[i];
            uint32_t j = i + 1;
            if (p < 0.5) {
                while (j < V) {
                    double r = rng_double(&st);
                    double skip_d = floor(log(1.0 - r) * inv_log_q);
                    if (skip_d >= (double)(V - j)) {
                        break;
                    }
                    j += (uint32_t)skip_d;
                    col_idx[cursor[u]++] = perm[j];
                    j++;
                }
            } else {
                for (; j < V; j++) {
                    if (rng_double(&st) < p) {
                        col_idx[cursor[u]++] = perm[j];
                    }
                }
            }
        }
    }

    free(cursor);
    if (!perm_out) {
        free(perm);
    }
    out->V = V;
    out->E = total_edges;
    out->row_ptr = row_ptr;
    out->col_idx = col_idx;
}

static inline void sample_dag_adjlist(uint32_t V, double p, uint64_t seed, GraphAdjList *out) {
    uint32_t *perm = (uint32_t *)xmalloc((size_t)V * sizeof(uint32_t));
    build_random_perm(V, seed ^ 0xA5A5A5A5A5A5A5A5ULL, perm, NULL);

    EdgeNode **head = (EdgeNode **)xcalloc(V, sizeof(EdgeNode *));
    uint64_t total_edges = 0;
    double inv_log_q = (p > 0.0 && p < 0.5) ? (1.0 / log(1.0 - p)) : 0.0;

    if (p > 0.0 && V > 1) {
        uint64_t st = seed;
        for (uint32_t i = 0; i < V - 1; i++) {
            uint32_t u = perm[i];
            uint32_t j = i + 1;
            if (p < 0.5) {
                while (j < V) {
                    double r = rng_double(&st);
                    double skip_d = floor(log(1.0 - r) * inv_log_q);
                    if (skip_d >= (double)(V - j)) {
                        break;
                    }
                    j += (uint32_t)skip_d;
                    EdgeNode *node = (EdgeNode *)xmalloc(sizeof(EdgeNode));
                    node->to = perm[j];
                    node->next = head[u];
                    head[u] = node;
                    total_edges++;
                    j++;
                }
            } else {
                for (; j < V; j++) {
                    if (rng_double(&st) < p) {
                        EdgeNode *node = (EdgeNode *)xmalloc(sizeof(EdgeNode));
                        node->to = perm[j];
                        node->next = head[u];
                        head[u] = node;
                        total_edges++;
                    }
                }
            }
        }
    }

    free(perm);
    out->V = V;
    out->E = total_edges;
    out->head = head;
}

/* --------------------------------------------------------------------------
 * Build CSR / AdjList from an Explicit Edge List (used for small examples & tests)
 * -------------------------------------------------------------------------- */

static inline void build_csr_from_edges(uint32_t V, uint64_t E, const DirectedEdge *edges, GraphCSR *out) {
    uint64_t *deg = (uint64_t *)xcalloc((size_t)V + 1U, sizeof(uint64_t));
    for (uint64_t e = 0; e < E; e++) {
        deg[edges[e].u]++;
    }
    uint64_t *row_ptr = (uint64_t *)xmalloc(((size_t)V + 1U) * sizeof(uint64_t));
    uint64_t *cursor = (uint64_t *)xmalloc((size_t)V * sizeof(uint64_t));
    row_ptr[0] = 0;
    for (uint32_t u = 0; u < V; u++) {
        cursor[u] = row_ptr[u];
        row_ptr[u + 1] = row_ptr[u] + deg[u];
    }
    free(deg);

    uint32_t *col_idx = (uint32_t *)xmalloc((E > 0 ? (size_t)E : 1U) * sizeof(uint32_t));
    for (uint64_t e = 0; e < E; e++) {
        col_idx[cursor[edges[e].u]++] = edges[e].v;
    }
    free(cursor);

    out->V = V;
    out->E = E;
    out->row_ptr = row_ptr;
    out->col_idx = col_idx;
}

static inline void build_adjlist_from_edges(uint32_t V, uint64_t E, const DirectedEdge *edges, GraphAdjList *out) {
    EdgeNode **head = (EdgeNode **)xcalloc(V, sizeof(EdgeNode *));
    for (uint64_t e = 0; e < E; e++) {
        EdgeNode *node = (EdgeNode *)xmalloc(sizeof(EdgeNode));
        node->to = edges[e].v;
        node->next = head[edges[e].u];
        head[edges[e].u] = node;
    }
    out->V = V;
    out->E = E;
    out->head = head;
}

static inline void adjlist_from_csr(const GraphCSR *csr, GraphAdjList *out) {
    EdgeNode **head = (EdgeNode **)xcalloc(csr->V, sizeof(EdgeNode *));
    for (uint32_t u = 0; u < csr->V; u++) {
        for (uint64_t ei = csr->row_ptr[u]; ei < csr->row_ptr[u + 1]; ei++) {
            EdgeNode *node = (EdgeNode *)xmalloc(sizeof(EdgeNode));
            node->to = csr->col_idx[ei];
            node->next = head[u];
            head[u] = node;
        }
    }
    out->V = csr->V;
    out->E = csr->E;
    out->head = head;
}

/* --------------------------------------------------------------------------
 * Guaranteed Cycle Injection via Forward Walks in a Base CSR DAG
 *   placement: "any", "early" [0, 0.2V), "middle" [0.4V, 0.6V), "late" [0.8V, 1.0V)
 * -------------------------------------------------------------------------- */

static inline int edge_exists_in_list(const DirectedEdge *list, uint32_t len, uint32_t u, uint32_t v) {
    for (uint32_t i = 0; i < len; i++) {
        if (list[i].u == u && list[i].v == v) {
            return 1;
        }
    }
    return 0;
}

static inline uint32_t inject_cycles_csr(const GraphCSR *base, const uint32_t *perm,
                                         uint32_t k_cycles, const char *placement,
                                         uint64_t seed, GraphCSR *out) {
    if (k_cycles == 0 || base->V < 2 || base->E == 0) {
        out->V = base->V;
        out->E = base->E;
        out->row_ptr = (uint64_t *)xmalloc(((size_t)base->V + 1U) * sizeof(uint64_t));
        memcpy(out->row_ptr, base->row_ptr, ((size_t)base->V + 1U) * sizeof(uint64_t));
        out->col_idx = (uint32_t *)xmalloc((base->E > 0 ? (size_t)base->E : 1U) * sizeof(uint32_t));
        if (base->E > 0) {
            memcpy(out->col_idx, base->col_idx, (size_t)base->E * sizeof(uint32_t));
        }
        return 0;
    }

    uint32_t lo = 0;
    uint32_t hi = base->V;
    if (strcmp(placement, "early") == 0) {
        lo = 0;
        hi = (uint32_t)(0.20 * (double)base->V);
        if (hi < 2) hi = base->V;
    } else if (strcmp(placement, "middle") == 0) {
        lo = (uint32_t)(0.40 * (double)base->V);
        hi = (uint32_t)(0.60 * (double)base->V);
        if (hi <= lo) { lo = 0; hi = base->V; }
    } else if (strcmp(placement, "late") == 0) {
        lo = (uint32_t)(0.80 * (double)base->V);
        hi = base->V;
        if (hi <= lo) { lo = 0; hi = base->V; }
    }

    uint64_t st = seed;
    DirectedEdge *extra = (DirectedEdge *)xmalloc((size_t)k_cycles * sizeof(DirectedEdge));
    uint32_t added = 0;
    uint32_t max_attempts = k_cycles * 100U + 1000U;

    for (uint32_t attempt = 0; attempt < max_attempts && added < k_cycles; attempt++) {
        uint32_t rank = lo + (uint32_t)(rng_next(&st) % (uint64_t)(hi - lo));
        uint32_t v = perm ? perm[rank] : rank;
        uint64_t deg_v = base->row_ptr[v + 1] - base->row_ptr[v];
        if (deg_v == 0) {
            continue;
        }

        uint32_t walk_len = 2U + (uint32_t)(rng_next(&st) % 7ULL); /* 2..8 hops */
        uint32_t cur = v;
        uint32_t steps_taken = 0;
        for (uint32_t s = 0; s < walk_len; s++) {
            uint64_t d = base->row_ptr[cur + 1] - base->row_ptr[cur];
            if (d == 0) {
                break;
            }
            uint64_t pick = base->row_ptr[cur] + (rng_next(&st) % d);
            cur = base->col_idx[pick];
            steps_taken++;
        }

        if (steps_taken >= 1 && cur != v && !edge_exists_in_list(extra, added, cur, v)) {
            extra[added].u = cur;
            extra[added].v = v;
            added++;
        }
    }

    /* Rebuild CSR with base edges + extra back-edges */
    uint32_t V = base->V;
    uint64_t new_E = base->E + (uint64_t)added;
    uint64_t *new_row_ptr = (uint64_t *)xmalloc(((size_t)V + 1U) * sizeof(uint64_t));
    uint64_t *extra_deg = (uint64_t *)xcalloc(V, sizeof(uint64_t));
    for (uint32_t i = 0; i < added; i++) {
        extra_deg[extra[i].u]++;
    }

    new_row_ptr[0] = 0;
    for (uint32_t u = 0; u < V; u++) {
        uint64_t base_deg = base->row_ptr[u + 1] - base->row_ptr[u];
        new_row_ptr[u + 1] = new_row_ptr[u] + base_deg + extra_deg[u];
    }

    uint32_t *new_col_idx = (uint32_t *)xmalloc((new_E > 0 ? (size_t)new_E : 1U) * sizeof(uint32_t));
    uint64_t *cursor = (uint64_t *)xmalloc((size_t)V * sizeof(uint64_t));
    for (uint32_t u = 0; u < V; u++) {
        uint64_t base_start = base->row_ptr[u];
        uint64_t base_deg = base->row_ptr[u + 1] - base_start;
        uint64_t dst = new_row_ptr[u];
        if (base_deg > 0) {
            memcpy(&new_col_idx[dst], &base->col_idx[base_start], (size_t)base_deg * sizeof(uint32_t));
        }
        cursor[u] = dst + base_deg;
    }
    for (uint32_t i = 0; i < added; i++) {
        new_col_idx[cursor[extra[i].u]++] = extra[i].v;
    }

    free(cursor);
    free(extra_deg);
    free(extra);

    out->V = V;
    out->E = new_E;
    out->row_ptr = new_row_ptr;
    out->col_idx = new_col_idx;
    return added;
}

#endif /* GRAPH_COMMON_H */
