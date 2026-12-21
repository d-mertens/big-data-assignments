#ifndef MEDICAL_COMMON_H
#define MEDICAL_COMMON_H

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

#define ALERT_OK       0U
#define ALERT_WARN     1U
#define ALERT_CRITICAL 2U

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
 * Deterministic PRNG (splitmix64) & Allocation Helpers
 * -------------------------------------------------------------------------- */

static inline uint64_t rng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double rng_double(uint64_t *state) {
    return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_normal_approx(uint64_t *state) {
    /* Irwin-Hall approximation (mean 0, std ~1) */
    double sum = 0.0;
    for (int i = 0; i < 12; i++) {
        sum += rng_double(state);
    }
    return sum - 6.0;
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
 * Vital Signs Telemetry & Clinical Alert Evaluation
 * -------------------------------------------------------------------------- */

typedef struct {
    uint32_t timestamp;
    float hr;   /* Heart rate (bpm) */
    float spo2; /* Oxygen saturation (%) */
    float sbp;  /* Systolic blood pressure (mmHg) */
} VitalSample; /* 16 bytes */

typedef struct {
    float base_hr;
    float base_spo2;
    float base_sbp;
} PatientBaseline;

typedef struct {
    float risk;
    uint8_t alert_level;
} EvalResult;

static inline PatientBaseline init_patient_baseline(uint32_t pid) {
    uint64_t st = 0x517CC1B727220A95ULL ^ ((uint64_t)pid * 0x9E3779B97F4A7C15ULL);
    PatientBaseline b;
    b.base_hr = 65.0f + (float)(rng_double(&st) * 17.0);   /* 65..82 bpm */
    b.base_spo2 = 96.0f + (float)(rng_double(&st) * 2.5);  /* 96..98.5 % */
    b.base_sbp = 115.0f + (float)(rng_double(&st) * 20.0); /* 115..135 mmHg */
    return b;
}

static inline VitalSample generate_sample(uint32_t pid, uint32_t ts, const PatientBaseline *base) {
    uint64_t st = ((uint64_t)pid << 32) ^ ((uint64_t)ts * 0xBF58476D1CE4E5B9ULL) ^ 0x20261220ULL;
    VitalSample s;
    s.timestamp = ts;
    s.hr = base->base_hr + (float)(rng_normal_approx(&st) * 2.8);
    s.spo2 = base->base_spo2 + (float)(rng_normal_approx(&st) * 0.6);
    s.sbp = base->base_sbp + (float)(rng_normal_approx(&st) * 4.5);

    /* Inject occasional critical / warning clinical episodes (~0.25% rate) */
    double ev = rng_double(&st);
    if (ev < 0.0025) {
        uint64_t kind = rng_next(&st) % 4ULL;
        if (kind == 0) {
            s.spo2 = 84.0f + (float)(rng_double(&st) * 4.5); /* acute hypoxia */
        } else if (kind == 1) {
            s.hr = 134.0f + (float)(rng_double(&st) * 20.0); /* tachycardia */
        } else if (kind == 2) {
            s.sbp = 75.0f + (float)(rng_double(&st) * 12.0); /* hypotension */
        } else {
            s.hr = base->base_hr + 24.0f; /* sharp deviation (>3 SD) */
            s.spo2 = 91.5f;
        }
    }

    if (s.spo2 > 100.0f) s.spo2 = 100.0f;
    if (s.spo2 < 50.0f) s.spo2 = 50.0f;
    if (s.hr < 25.0f) s.hr = 25.0f;
    if (s.sbp < 50.0f) s.sbp = 50.0f;
    return s;
}

static inline EvalResult evaluate_risk(const VitalSample *s,
                                       double mean_hr, double std_hr,
                                       double mean_spo2, double std_spo2,
                                       double mean_sbp, double std_sbp) {
    /* Floor physiological std devs to keep z-scores stable during flat windows */
    double d_hr = (std_hr > 0.5) ? std_hr : 0.5;
    double d_sp = (std_spo2 > 0.2) ? std_spo2 : 0.2;
    double d_bp = (std_sbp > 1.0) ? std_sbp : 1.0;

    double z_hr = fabs(((double)s->hr - mean_hr) / d_hr);
    double z_sp = (mean_spo2 - (double)s->spo2) / d_sp;
    if (z_sp < 0.0) z_sp = 0.0;
    double z_bp = fabs(((double)s->sbp - mean_sbp) / d_bp);

    double risk = 0.35 * z_hr + 0.40 * z_sp + 0.25 * z_bp;
    uint8_t level = ALERT_OK;

    if (s->spo2 < 90.0f || s->hr < 45.0f || s->hr > 130.0f ||
        s->sbp < 90.0f || s->sbp > 180.0f || risk >= 4.5) {
        level = ALERT_CRITICAL;
    } else if (s->spo2 < 93.0f || risk >= 2.5) {
        level = ALERT_WARN;
    }

    EvalResult res;
    res.risk = (float)risk;
    res.alert_level = level;
    return res;
}

#endif /* MEDICAL_COMMON_H */
