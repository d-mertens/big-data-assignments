#ifndef MONITORING_ENGINES_H
#define MONITORING_ENGINES_H

#include "medical_common.h"

static inline double safe_std(double sum, double sum2, uint32_t count) {
    if (count < 2) {
        return 0.0;
    }
    double n = (double)count;
    double mean = sum / n;
    double var = (sum2 / n) - (mean * mean);
    if (var < 0.0) {
        var = 0.0;
    }
    return sqrt(var);
}

/* --------------------------------------------------------------------------
 * Late Binding Engine (Baseline: O(W) Full-Window Recomputation per Event)
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t P;
    uint32_t cap_W;     /* Allocated ring buffer capacity per patient */
    uint32_t active_W;  /* Active lookback window (<= cap_W) */
    uint32_t *head;     /* Next write slot in [0, cap_W) */
    uint32_t *count;    /* Number of valid samples in ring [0, cap_W] */
    VitalSample *ring;  /* P * cap_W raw samples */
} LateEngine;

static inline LateEngine late_create(uint32_t P, uint32_t cap_W, uint32_t active_W) {
    LateEngine e;
    e.P = P;
    e.cap_W = cap_W;
    e.active_W = (active_W <= cap_W) ? active_W : cap_W;
    e.head = (uint32_t *)xcalloc(P, sizeof(uint32_t));
    e.count = (uint32_t *)xcalloc(P, sizeof(uint32_t));
    e.ring = (VitalSample *)xcalloc((size_t)P * (size_t)cap_W, sizeof(VitalSample));
    return e;
}

static inline void late_free(LateEngine *e) {
    free(e->ring);
    free(e->count);
    free(e->head);
    e->ring = NULL;
    e->count = NULL;
    e->head = NULL;
}

static inline EvalResult late_query_alert(const LateEngine *e, uint32_t pid) {
    uint32_t total = e->count[pid];
    uint32_t w = (total < e->active_W) ? total : e->active_W;
    if (w == 0) {
        EvalResult r = {0.0f, ALERT_OK};
        return r;
    }
    const VitalSample *base = &e->ring[(size_t)pid * (size_t)e->cap_W];
    uint32_t cap = e->cap_W;
    uint32_t latest_idx = (e->head[pid] + cap - 1U) % cap;

    double s_hr = 0.0, s_hr2 = 0.0;
    double s_sp = 0.0, s_sp2 = 0.0;
    double s_bp = 0.0, s_bp2 = 0.0;

    for (uint32_t k = 0; k < w; k++) {
        uint32_t idx = (latest_idx + cap - k) % cap;
        double hr = (double)base[idx].hr;
        double sp = (double)base[idx].spo2;
        double bp = (double)base[idx].sbp;
        s_hr += hr; s_hr2 += hr * hr;
        s_sp += sp; s_sp2 += sp * sp;
        s_bp += bp; s_bp2 += bp * bp;
    }

    double inv_w = 1.0 / (double)w;
    return evaluate_risk(
        &base[latest_idx],
        s_hr * inv_w, safe_std(s_hr, s_hr2, w),
        s_sp * inv_w, safe_std(s_sp, s_sp2, w),
        s_bp * inv_w, safe_std(s_bp, s_bp2, w)
    );
}

static inline EvalResult late_ingest_and_eval(LateEngine *e, uint32_t pid, VitalSample s) {
    VitalSample *base = &e->ring[(size_t)pid * (size_t)e->cap_W];
    uint32_t pos = e->head[pid];
    base[pos] = s;
    e->head[pid] = (pos + 1U) % e->cap_W;
    if (e->count[pid] < e->cap_W) {
        e->count[pid]++;
    }
    return late_query_alert(e, pid);
}

static inline void late_change_window(LateEngine *e, uint32_t new_W) {
    e->active_W = (new_W <= e->cap_W) ? new_W : e->cap_W;
}

static inline size_t late_ring_bytes(const LateEngine *e) {
    return (size_t)e->P * (size_t)e->cap_W * sizeof(VitalSample);
}

/* --------------------------------------------------------------------------
 * Early Binding Engine (O(1) Incremental Materialized Hot Patient State)
 * -------------------------------------------------------------------------- */

typedef struct {
    double sum_hr;
    double sum_hr2;
    double sum_spo2;
    double sum_spo2_2;
    double sum_sbp;
    double sum_sbp2;
    float last_risk;
    uint32_t last_ts;
    uint32_t version;
    uint32_t active_count;
    uint8_t alert_level;
    uint8_t stale_flag;
    uint8_t _pad[6];
} HotPatientState; /* 72 bytes (fits in ~1-2 cache lines, compact hot store) */

typedef struct {
    uint32_t P;
    uint32_t cap_W;
    uint32_t active_W;
    uint32_t *head;
    uint32_t *count;
    VitalSample *ring;     /* Cold/history buffer for eviction, audit, and rule rebuild */
    HotPatientState *hot;  /* Hot materialized state for O(1) alert lookup */
} EarlyEngine;

static inline EarlyEngine early_create(uint32_t P, uint32_t cap_W, uint32_t active_W) {
    EarlyEngine e;
    e.P = P;
    e.cap_W = cap_W;
    e.active_W = (active_W <= cap_W) ? active_W : cap_W;
    e.head = (uint32_t *)xcalloc(P, sizeof(uint32_t));
    e.count = (uint32_t *)xcalloc(P, sizeof(uint32_t));
    e.ring = (VitalSample *)xcalloc((size_t)P * (size_t)cap_W, sizeof(VitalSample));
    e.hot = (HotPatientState *)xcalloc(P, sizeof(HotPatientState));
    return e;
}

static inline void early_free(EarlyEngine *e) {
    free(e->hot);
    free(e->ring);
    free(e->count);
    free(e->head);
    e->hot = NULL;
    e->ring = NULL;
    e->count = NULL;
    e->head = NULL;
}

static inline void early_recompute_single_hot(EarlyEngine *e, uint32_t pid) {
    uint32_t total = e->count[pid];
    uint32_t w = (total < e->active_W) ? total : e->active_W;
    HotPatientState *hs = &e->hot[pid];
    memset(hs, 0, sizeof(*hs));
    if (w == 0) {
        return;
    }

    const VitalSample *base = &e->ring[(size_t)pid * (size_t)e->cap_W];
    uint32_t cap = e->cap_W;
    uint32_t latest_idx = (e->head[pid] + cap - 1U) % cap;

    double s_hr = 0.0, s_hr2 = 0.0;
    double s_sp = 0.0, s_sp2 = 0.0;
    double s_bp = 0.0, s_bp2 = 0.0;

    for (uint32_t k = 0; k < w; k++) {
        uint32_t idx = (latest_idx + cap - k) % cap;
        double hr = (double)base[idx].hr;
        double sp = (double)base[idx].spo2;
        double bp = (double)base[idx].sbp;
        s_hr += hr; s_hr2 += hr * hr;
        s_sp += sp; s_sp2 += sp * sp;
        s_bp += bp; s_bp2 += bp * bp;
    }

    double inv_w = 1.0 / (double)w;
    EvalResult er = evaluate_risk(
        &base[latest_idx],
        s_hr * inv_w, safe_std(s_hr, s_hr2, w),
        s_sp * inv_w, safe_std(s_sp, s_sp2, w),
        s_bp * inv_w, safe_std(s_bp, s_bp2, w)
    );

    hs->sum_hr = s_hr;
    hs->sum_hr2 = s_hr2;
    hs->sum_spo2 = s_sp;
    hs->sum_spo2_2 = s_sp2;
    hs->sum_sbp = s_bp;
    hs->sum_sbp2 = s_bp2;
    hs->active_count = w;
    hs->last_ts = base[latest_idx].timestamp;
    hs->last_risk = er.risk;
    hs->alert_level = er.alert_level;
    hs->stale_flag = 0;
    hs->version = 1;
}

static inline EvalResult early_ingest_and_eval(EarlyEngine *e, uint32_t pid, VitalSample s) {
    VitalSample *base = &e->ring[(size_t)pid * (size_t)e->cap_W];
    HotPatientState *hs = &e->hot[pid];
    uint32_t cap = e->cap_W;
    uint32_t pos = e->head[pid];

    /* Evict sample leaving the active sliding window of length active_W */
    if (hs->active_count == e->active_W) {
        uint32_t evict_idx = (pos + cap - e->active_W) % cap;
        double o_hr = (double)base[evict_idx].hr;
        double o_sp = (double)base[evict_idx].spo2;
        double o_bp = (double)base[evict_idx].sbp;
        hs->sum_hr -= o_hr;
        hs->sum_hr2 -= o_hr * o_hr;
        hs->sum_spo2 -= o_sp;
        hs->sum_spo2_2 -= o_sp * o_sp;
        hs->sum_sbp -= o_bp;
        hs->sum_sbp2 -= o_bp * o_bp;
    } else {
        hs->active_count++;
    }

    base[pos] = s;
    e->head[pid] = (pos + 1U) % cap;
    if (e->count[pid] < cap) {
        e->count[pid]++;
    }

    double n_hr = (double)s.hr;
    double n_sp = (double)s.spo2;
    double n_bp = (double)s.sbp;
    hs->sum_hr += n_hr;
    hs->sum_hr2 += n_hr * n_hr;
    hs->sum_spo2 += n_sp;
    hs->sum_spo2_2 += n_sp * n_sp;
    hs->sum_sbp += n_bp;
    hs->sum_sbp2 += n_bp * n_bp;

    uint32_t w = hs->active_count;
    double inv_w = 1.0 / (double)w;
    EvalResult er = evaluate_risk(
        &s,
        hs->sum_hr * inv_w, safe_std(hs->sum_hr, hs->sum_hr2, w),
        hs->sum_spo2 * inv_w, safe_std(hs->sum_spo2, hs->sum_spo2_2, w),
        hs->sum_sbp * inv_w, safe_std(hs->sum_sbp, hs->sum_sbp2, w)
    );

    hs->last_risk = er.risk;
    hs->alert_level = er.alert_level;
    hs->last_ts = s.timestamp;
    hs->stale_flag = 0;
    hs->version++;
    return er;
}

/* Reconciled Early Binding for timestamp-indexed (1 Hz) out-of-order streams.
 * If s.timestamp is older than last_ts but still inside the active window,
 * replaces the historical slot and adjusts running sums without corrupting
 * the current patient reading or eviction cursor. */
static inline EvalResult early_ingest_reconciled(EarlyEngine *e, uint32_t pid, VitalSample s) {
    HotPatientState *hs = &e->hot[pid];
    if (hs->active_count == 0 || s.timestamp > hs->last_ts) {
        return early_ingest_and_eval(e, pid, s);
    }

    uint32_t age = hs->last_ts - s.timestamp;
    if (age >= e->active_W) {
        /* Outside watermark / expired window: drop from hot state */
        EvalResult er = {hs->last_risk, hs->alert_level};
        return er;
    }

    /* Update historical slot at offset `age` behind latest */
    VitalSample *base = &e->ring[(size_t)pid * (size_t)e->cap_W];
    uint32_t cap = e->cap_W;
    uint32_t latest_idx = (e->head[pid] + cap - 1U) % cap;
    uint32_t slot = (latest_idx + cap - age) % cap;
    VitalSample old = base[slot];
    base[slot] = s;

    hs->sum_hr += (double)s.hr - (double)old.hr;
    hs->sum_hr2 += (double)s.hr * (double)s.hr - (double)old.hr * (double)old.hr;
    hs->sum_spo2 += (double)s.spo2 - (double)old.spo2;
    hs->sum_spo2_2 += (double)s.spo2 * (double)s.spo2 - (double)old.spo2 * (double)old.spo2;
    hs->sum_sbp += (double)s.sbp - (double)old.sbp;
    hs->sum_sbp2 += (double)s.sbp * (double)s.sbp - (double)old.sbp * (double)old.sbp;

    uint32_t w = hs->active_count;
    double inv_w = 1.0 / (double)w;
    EvalResult er = evaluate_risk(
        &base[latest_idx],
        hs->sum_hr * inv_w, safe_std(hs->sum_hr, hs->sum_hr2, w),
        hs->sum_spo2 * inv_w, safe_std(hs->sum_spo2, hs->sum_spo2_2, w),
        hs->sum_sbp * inv_w, safe_std(hs->sum_sbp, hs->sum_sbp2, w)
    );
    hs->last_risk = er.risk;
    hs->alert_level = er.alert_level;
    hs->version++;
    return er;
}

static inline EvalResult early_query_alert(const EarlyEngine *e, uint32_t pid) {
    const HotPatientState *hs = &e->hot[pid];
    EvalResult r;
    r.risk = hs->last_risk;
    r.alert_level = hs->alert_level;
    return r;
}

static inline void early_rebuild_window(EarlyEngine *e, uint32_t new_W) {
    e->active_W = (new_W <= e->cap_W) ? new_W : e->cap_W;
    for (uint32_t pid = 0; pid < e->P; pid++) {
        early_recompute_single_hot(e, pid);
    }
}

static inline size_t early_hot_bytes(const EarlyEngine *e) {
    return (size_t)e->P * sizeof(HotPatientState);
}

static inline size_t early_ring_bytes(const EarlyEngine *e) {
    return (size_t)e->P * (size_t)e->cap_W * sizeof(VitalSample);
}

#endif /* MONITORING_ENGINES_H */
