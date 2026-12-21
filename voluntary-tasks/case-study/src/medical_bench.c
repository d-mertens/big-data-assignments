#include "monitoring_engines.h"

static volatile uint64_t CHECKSUM_SINK = 0;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile(double *sorted, size_t n, double p) {
    if (n == 0) return 0.0;
    if (n == 1) return sorted[0];
    double idx = (p / 100.0) * (double)(n - 1);
    size_t lo = (size_t)floor(idx);
    size_t hi = (size_t)ceil(idx);
    if (lo == hi) return sorted[lo];
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static void prefill_late(LateEngine *e, const PatientBaseline *bases, uint32_t fill_W) {
    for (uint32_t p = 0; p < e->P; p++) {
        uint32_t offset = (fill_W <= e->cap_W) ? fill_W : e->cap_W;
        for (uint32_t ts = 1; ts <= offset; ts++) {
            VitalSample s = generate_sample(p, ts, &bases[p]);
            e->ring[(size_t)p * (size_t)e->cap_W + e->head[p]] = s;
            e->head[p] = (e->head[p] + 1U) % e->cap_W;
            if (e->count[p] < e->cap_W) e->count[p]++;
        }
    }
}

static void prefill_early(EarlyEngine *e, const PatientBaseline *bases, uint32_t fill_W) {
    for (uint32_t p = 0; p < e->P; p++) {
        uint32_t offset = (fill_W <= e->cap_W) ? fill_W : e->cap_W;
        for (uint32_t ts = 1; ts <= offset; ts++) {
            VitalSample s = generate_sample(p, ts, &bases[p]);
            e->ring[(size_t)p * (size_t)e->cap_W + e->head[p]] = s;
            e->head[p] = (e->head[p] + 1U) % e->cap_W;
            if (e->count[p] < e->cap_W) e->count[p]++;
        }
        early_recompute_single_hot(e, p);
    }
}

/* --------------------------------------------------------------------------
 * Mode 1: Window Scaling (P=1000, W in {60, 300, 900, 1800, 3600})
 * -------------------------------------------------------------------------- */
static void run_window_scaling(const char *out_path) {
    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", out_path);
        exit(1);
    }
    fprintf(fp, "engine,P,W,events,p50_us,p95_us,p99_us,p999_us,total_sec,throughput_eps,"
                "query_p50_ns,query_p99_ns,alerts_critical,checksum\n");

    const uint32_t P = 1000;
    const uint32_t N_EVENTS = 100000;
    const uint32_t N_QUERIES = 100000;
    const uint32_t ws[] = {60, 300, 900, 1800, 3600};

    PatientBaseline *bases = (PatientBaseline *)xmalloc((size_t)P * sizeof(PatientBaseline));
    for (uint32_t p = 0; p < P; p++) bases[p] = init_patient_baseline(p);

    VitalSample *stream = (VitalSample *)xmalloc((size_t)N_EVENTS * sizeof(VitalSample));
    uint32_t *stream_pid = (uint32_t *)xmalloc((size_t)N_EVENTS * sizeof(uint32_t));
    double *lat_us = (double *)xmalloc((size_t)N_EVENTS * sizeof(double));
    double *qlat_ns = (double *)xmalloc((size_t)N_QUERIES * sizeof(double));
    uint32_t *qpids = (uint32_t *)xmalloc((size_t)N_QUERIES * sizeof(uint32_t));

    uint64_t qst = 0x123456789ABCDEF0ULL;
    for (uint32_t i = 0; i < N_QUERIES; i++) {
        qpids[i] = (uint32_t)(rng_next(&qst) % P);
    }

    printf("=== Window Scaling (P=%u, events=%u) ===\n", P, N_EVENTS);
    for (size_t wi = 0; wi < sizeof(ws) / sizeof(ws[0]); wi++) {
        uint32_t W = ws[wi];
        for (uint32_t i = 0; i < N_EVENTS; i++) {
            uint32_t p = i % P;
            uint32_t ts = W + 1U + (i / P);
            stream_pid[i] = p;
            stream[i] = generate_sample(p, ts, &bases[p]);
        }

        /* Late Binding */
        {
            LateEngine le = late_create(P, W, W);
            prefill_late(&le, bases, W);
            /* Measure per-event latency in batches of 100 to stay well above macOS 1 us timer granularity */
            const uint32_t BATCH = 100;
            const uint32_t N_BATCH = N_EVENTS / BATCH;
            uint64_t crit = 0, cs = 0;
            double total_t0 = get_time_sec();
            for (uint32_t b = 0; b < N_BATCH; b++) {
                uint32_t base_i = b * BATCH;
                double t0 = get_time_sec();
                for (uint32_t k = 0; k < BATCH; k++) {
                    uint32_t i = base_i + k;
                    EvalResult er = late_ingest_and_eval(&le, stream_pid[i], stream[i]);
                    if (er.alert_level == ALERT_CRITICAL) crit++;
                    cs ^= (uint64_t)er.alert_level + (uint64_t)(er.risk * 100.0f);
                }
                double t1 = get_time_sec();
                lat_us[b] = ((t1 - t0) * 1e6) / (double)BATCH;
            }
            double elapsed = get_time_sec() - total_t0;
            CHECKSUM_SINK ^= cs;

            qsort(lat_us, N_BATCH, sizeof(double), cmp_double);
            double p50 = percentile(lat_us, N_BATCH, 50.0);
            double p95 = percentile(lat_us, N_BATCH, 95.0);
            double p99 = percentile(lat_us, N_BATCH, 99.0);
            double p999 = percentile(lat_us, N_BATCH, 99.9);
            double tput = (double)N_EVENTS / elapsed;

            /* Alert query latency (batched for sub-microsecond accuracy) */
            uint32_t nq = (W >= 1800) ? 20000 : N_QUERIES;
            uint32_t nq_batch = nq / BATCH;
            for (uint32_t b = 0; b < nq_batch; b++) {
                uint32_t base_i = b * BATCH;
                double t0 = get_time_sec();
                for (uint32_t k = 0; k < BATCH; k++) {
                    EvalResult qr = late_query_alert(&le, qpids[base_i + k]);
                    CHECKSUM_SINK ^= qr.alert_level;
                }
                double t1 = get_time_sec();
                qlat_ns[b] = ((t1 - t0) * 1e9) / (double)BATCH;
            }
            qsort(qlat_ns, nq_batch, sizeof(double), cmp_double);
            double qp50 = percentile(qlat_ns, nq_batch, 50.0);
            double qp99 = percentile(qlat_ns, nq_batch, 99.0);

            fprintf(fp, "late,%u,%u,%u,%.4f,%.4f,%.4f,%.4f,%.6f,%.2f,%.2f,%.2f,%llu,%llu\n",
                    P, W, N_EVENTS, p50, p95, p99, p999, elapsed, tput,
                    qp50, qp99, (unsigned long long)crit, (unsigned long long)cs);
            fflush(fp);
            printf("  [late ] W=%4u  p50=%7.3fus  p99=%7.3fus  tput=%10.0f eps  q_p50=%8.1fns  crit=%llu\n",
                   W, p50, p99, tput, qp50, (unsigned long long)crit);
            late_free(&le);
        }

        /* Early Binding */
        {
            EarlyEngine ee = early_create(P, W, W);
            prefill_early(&ee, bases, W);
            const uint32_t BATCH = 100;
            const uint32_t N_BATCH = N_EVENTS / BATCH;
            uint64_t crit = 0, cs = 0;
            double total_t0 = get_time_sec();
            for (uint32_t b = 0; b < N_BATCH; b++) {
                uint32_t base_i = b * BATCH;
                double t0 = get_time_sec();
                for (uint32_t k = 0; k < BATCH; k++) {
                    uint32_t i = base_i + k;
                    EvalResult er = early_ingest_and_eval(&ee, stream_pid[i], stream[i]);
                    if (er.alert_level == ALERT_CRITICAL) crit++;
                    cs ^= (uint64_t)er.alert_level + (uint64_t)(er.risk * 100.0f);
                }
                double t1 = get_time_sec();
                lat_us[b] = ((t1 - t0) * 1e6) / (double)BATCH;
            }
            double elapsed = get_time_sec() - total_t0;
            CHECKSUM_SINK ^= cs;

            qsort(lat_us, N_BATCH, sizeof(double), cmp_double);
            double p50 = percentile(lat_us, N_BATCH, 50.0);
            double p95 = percentile(lat_us, N_BATCH, 95.0);
            double p99 = percentile(lat_us, N_BATCH, 99.0);
            double p999 = percentile(lat_us, N_BATCH, 99.9);
            double tput = (double)N_EVENTS / elapsed;

            uint32_t nq_batch = N_QUERIES / BATCH;
            for (uint32_t b = 0; b < nq_batch; b++) {
                uint32_t base_i = b * BATCH;
                double t0 = get_time_sec();
                for (uint32_t k = 0; k < BATCH; k++) {
                    EvalResult qr = early_query_alert(&ee, qpids[base_i + k]);
                    CHECKSUM_SINK ^= qr.alert_level;
                }
                double t1 = get_time_sec();
                qlat_ns[b] = ((t1 - t0) * 1e9) / (double)BATCH;
            }
            qsort(qlat_ns, nq_batch, sizeof(double), cmp_double);
            double qp50 = percentile(qlat_ns, nq_batch, 50.0);
            double qp99 = percentile(qlat_ns, nq_batch, 99.0);

            fprintf(fp, "early,%u,%u,%u,%.4f,%.4f,%.4f,%.4f,%.6f,%.2f,%.2f,%.2f,%llu,%llu\n",
                    P, W, N_EVENTS, p50, p95, p99, p999, elapsed, tput,
                    qp50, qp99, (unsigned long long)crit, (unsigned long long)cs);
            fflush(fp);
            printf("  [early] W=%4u  p50=%7.3fus  p99=%7.3fus  tput=%10.0f eps  q_p50=%8.1fns  crit=%llu\n",
                   W, p50, p99, tput, qp50, (unsigned long long)crit);
            early_free(&ee);
        }
    }

    free(qpids);
    free(qlat_ns);
    free(lat_us);
    free(stream_pid);
    free(stream);
    free(bases);
    fclose(fp);
}

/* --------------------------------------------------------------------------
 * Mode 2: Isolated-Process Patient Scaling & RSS (W=900, P up to 25k)
 * -------------------------------------------------------------------------- */
static void run_patient_point(const char *engine, uint32_t P, uint32_t W, const char *out_path) {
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
        fprintf(fp, "engine,P,W,events,p50_us,p99_us,throughput_eps,query_p50_ns,query_p99_ns,"
                    "hot_state_mb,ring_history_mb,peak_rss_mb\n");
    }

    const uint32_t N_EVENTS = 50000;
    const uint32_t N_QUERIES = 50000;

    PatientBaseline *bases = (PatientBaseline *)xmalloc((size_t)P * sizeof(PatientBaseline));
    for (uint32_t p = 0; p < P; p++) bases[p] = init_patient_baseline(p);

    double *lat_us = (double *)xmalloc((size_t)N_EVENTS * sizeof(double));
    double *qlat_ns = (double *)xmalloc((size_t)N_QUERIES * sizeof(double));
    uint32_t *qpids = (uint32_t *)xmalloc((size_t)N_QUERIES * sizeof(uint32_t));
    uint64_t qst = 0xFEEDFACECAFEBABEULL ^ (uint64_t)P;
    for (uint32_t i = 0; i < N_QUERIES; i++) {
        qpids[i] = (uint32_t)(rng_next(&qst) % P);
    }

    const uint32_t BATCH = 100;
    const uint32_t N_BATCH = N_EVENTS / BATCH;
    const uint32_t NQ_BATCH = N_QUERIES / BATCH;

    if (strcmp(engine, "late") == 0) {
        LateEngine le = late_create(P, W, W);
        prefill_late(&le, bases, W);
        double total_t0 = get_time_sec();
        for (uint32_t b = 0; b < N_BATCH; b++) {
            uint32_t base_i = b * BATCH;
            double t0 = get_time_sec();
            for (uint32_t k = 0; k < BATCH; k++) {
                uint32_t i = base_i + k;
                uint32_t p = (uint32_t)(i % P);
                uint32_t ts = W + 1U + (i / P);
                VitalSample s = generate_sample(p, ts, &bases[p]);
                EvalResult er = late_ingest_and_eval(&le, p, s);
                CHECKSUM_SINK ^= er.alert_level;
            }
            double t1 = get_time_sec();
            lat_us[b] = ((t1 - t0) * 1e6) / (double)BATCH;
        }
        double elapsed = get_time_sec() - total_t0;
        qsort(lat_us, N_BATCH, sizeof(double), cmp_double);

        for (uint32_t b = 0; b < NQ_BATCH; b++) {
            uint32_t base_i = b * BATCH;
            double t0 = get_time_sec();
            for (uint32_t k = 0; k < BATCH; k++) {
                EvalResult qr = late_query_alert(&le, qpids[base_i + k]);
                CHECKSUM_SINK ^= qr.alert_level;
            }
            double t1 = get_time_sec();
            qlat_ns[b] = ((t1 - t0) * 1e9) / (double)BATCH;
        }
        qsort(qlat_ns, NQ_BATCH, sizeof(double), cmp_double);

        double ring_mb = (double)late_ring_bytes(&le) / (1024.0 * 1024.0);
        double rss_mb = get_peak_rss_mb();
        fprintf(fp, "late,%u,%u,%u,%.4f,%.4f,%.2f,%.2f,%.2f,0.0000,%.4f,%.3f\n",
                P, W, N_EVENTS,
                percentile(lat_us, N_BATCH, 50.0),
                percentile(lat_us, N_BATCH, 99.0),
                (double)N_EVENTS / elapsed,
                percentile(qlat_ns, NQ_BATCH, 50.0),
                percentile(qlat_ns, NQ_BATCH, 99.0),
                ring_mb, rss_mb);
        printf("  [patient late ] P=%5u W=%u p50=%.3fus p99=%.3fus q_p50=%.1fns ring=%.2fMB rss=%.2fMB\n",
               P, W, percentile(lat_us, N_BATCH, 50.0), percentile(lat_us, N_BATCH, 99.0),
               percentile(qlat_ns, NQ_BATCH, 50.0), ring_mb, rss_mb);
        late_free(&le);
    } else if (strcmp(engine, "early") == 0) {
        EarlyEngine ee = early_create(P, W, W);
        prefill_early(&ee, bases, W);
        double total_t0 = get_time_sec();
        for (uint32_t b = 0; b < N_BATCH; b++) {
            uint32_t base_i = b * BATCH;
            double t0 = get_time_sec();
            for (uint32_t k = 0; k < BATCH; k++) {
                uint32_t i = base_i + k;
                uint32_t p = (uint32_t)(i % P);
                uint32_t ts = W + 1U + (i / P);
                VitalSample s = generate_sample(p, ts, &bases[p]);
                EvalResult er = early_ingest_and_eval(&ee, p, s);
                CHECKSUM_SINK ^= er.alert_level;
            }
            double t1 = get_time_sec();
            lat_us[b] = ((t1 - t0) * 1e6) / (double)BATCH;
        }
        double elapsed = get_time_sec() - total_t0;
        qsort(lat_us, N_BATCH, sizeof(double), cmp_double);

        for (uint32_t b = 0; b < NQ_BATCH; b++) {
            uint32_t base_i = b * BATCH;
            double t0 = get_time_sec();
            for (uint32_t k = 0; k < BATCH; k++) {
                EvalResult qr = early_query_alert(&ee, qpids[base_i + k]);
                CHECKSUM_SINK ^= qr.alert_level;
            }
            double t1 = get_time_sec();
            qlat_ns[b] = ((t1 - t0) * 1e9) / (double)BATCH;
        }
        qsort(qlat_ns, NQ_BATCH, sizeof(double), cmp_double);

        double hot_mb = (double)early_hot_bytes(&ee) / (1024.0 * 1024.0);
        double ring_mb = (double)early_ring_bytes(&ee) / (1024.0 * 1024.0);
        double rss_mb = get_peak_rss_mb();
        fprintf(fp, "early,%u,%u,%u,%.4f,%.4f,%.2f,%.2f,%.2f,%.4f,%.4f,%.3f\n",
                P, W, N_EVENTS,
                percentile(lat_us, N_BATCH, 50.0),
                percentile(lat_us, N_BATCH, 99.0),
                (double)N_EVENTS / elapsed,
                percentile(qlat_ns, NQ_BATCH, 50.0),
                percentile(qlat_ns, NQ_BATCH, 99.0),
                hot_mb, ring_mb, rss_mb);
        printf("  [patient early] P=%5u W=%u p50=%.3fus p99=%.3fus q_p50=%.1fns hot=%.2fMB ring=%.2fMB rss=%.2fMB\n",
               P, W, percentile(lat_us, N_BATCH, 50.0), percentile(lat_us, N_BATCH, 99.0),
               percentile(qlat_ns, NQ_BATCH, 50.0), hot_mb, ring_mb, rss_mb);
        early_free(&ee);
    } else {
        fprintf(stderr, "FATAL: unknown engine '%s'\n", engine);
        exit(1);
    }

    free(qpids);
    free(qlat_ns);
    free(lat_us);
    free(bases);
    fclose(fp);
}

/* --------------------------------------------------------------------------
 * Mode 3: Early-Binding Tradeoffs (Rule-Change Backfill & Out-of-Order)
 * -------------------------------------------------------------------------- */
static void run_tradeoffs(const char *out_path) {
    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", out_path);
        exit(1);
    }
    fprintf(fp, "experiment,mode,P,W,late_pct,median_ms,alert_mismatches,total_evals,mismatch_pct,risk_mae\n");

    /* 3a. Rule-change state-rebuild cost: Early O(P*W) vs Late O(1) */
    const uint32_t ps[] = {100, 500, 1000, 5000, 10000, 25000};
    const uint32_t ws[] = {300, 900, 1800};

    printf("=== Rule-Change Rebuild Sweep ===\n");
    for (size_t wi = 0; wi < 3; wi++) {
        uint32_t W = ws[wi];
        for (size_t pi = 0; pi < sizeof(ps) / sizeof(ps[0]); pi++) {
            uint32_t P = ps[pi];
            PatientBaseline *bases = (PatientBaseline *)xmalloc((size_t)P * sizeof(PatientBaseline));
            for (uint32_t p = 0; p < P; p++) bases[p] = init_patient_baseline(p);

            EarlyEngine ee = early_create(P, W, W);
            prefill_early(&ee, bases, W);
            double times[5];
            for (int r = 0; r < 5; r++) {
                double t0 = get_time_sec();
                early_rebuild_window(&ee, W);
                times[r] = (get_time_sec() - t0) * 1000.0;
                CHECKSUM_SINK ^= ee.hot[0].alert_level;
            }
            qsort(times, 5, sizeof(double), cmp_double);
            double emed = percentile(times, 5, 50.0);
            fprintf(fp, "rebuild,early,%u,%u,0.00,%.4f,0,0,0.0000,0.000000\n", P, W, emed);
            printf("  [rebuild early] W=%4u P=%5u med=%.3f ms\n", W, P, emed);
            early_free(&ee);

            LateEngine le = late_create(P, W, W);
            double lt0 = get_time_sec();
            late_change_window(&le, W);
            double lms = (get_time_sec() - lt0) * 1000.0;
            fprintf(fp, "rebuild,late,%u,%u,0.00,%.6f,0,0,0.0000,0.000000\n", P, W, lms);
            late_free(&le);

            free(bases);
        }
    }

    /* 3b. Out-of-order delayed packet experiment (P=500, W=300, 500s/patient) */
    const uint32_t oP = 500, oW = 300, oT = 500;
    const double late_pcts[] = {0.0, 0.01, 0.05, 0.10};

    PatientBaseline *bases = (PatientBaseline *)xmalloc((size_t)oP * sizeof(PatientBaseline));
    for (uint32_t p = 0; p < oP; p++) bases[p] = init_patient_baseline(p + 9000);

    printf("=== Out-of-Order Telemetry Sweep (P=%u, W=%u, T=%u) ===\n", oP, oW, oT);
    for (size_t li = 0; li < sizeof(late_pcts) / sizeof(late_pcts[0]); li++) {
        double lp = late_pcts[li];
        LateEngine gt = late_create(oP, oW, oW);
        EarlyEngine naive = early_create(oP, oW, oW);
        EarlyEngine rec = early_create(oP, oW, oW);

        uint64_t total_evals = 0;
        uint64_t naive_mismatch = 0, rec_mismatch = 0;
        double naive_mae_sum = 0.0, rec_mae_sum = 0.0;
        double naive_ms = 0.0, rec_ms = 0.0;

        uint64_t st = 0xDEADBEEF12345678ULL + (uint64_t)li * 997ULL;
        for (uint32_t p = 0; p < oP; p++) {
            /* Track delayed samples (at most one active delayed slot offset per packet) */
            VitalSample delayed[64];
            uint32_t deliver_at[64];
            uint32_t ndel = 0;

            for (uint32_t ts = 1; ts <= oT; ts++) {
                VitalSample true_s = generate_sample(p + 9000, ts, &bases[p]);
                EvalResult gres = late_ingest_and_eval(&gt, p, true_s);

                int make_late = (lp > 0.0 && ts > 5 && ts + 30 <= oT && ndel < 60 && rng_double(&st) < lp);
                if (make_late) {
                    uint32_t delay = 5U + (uint32_t)(rng_next(&st) % 26ULL); /* 5..30s late */
                    delayed[ndel] = true_s;
                    deliver_at[ndel] = ts + delay;
                    ndel++;
                    /* Naive & reconciled see a missing/baseline placeholder until late arrival */
                    VitalSample ph = {ts, bases[p].base_hr, bases[p].base_spo2, bases[p].base_sbp};
                    double t0 = get_time_sec();
                    early_ingest_and_eval(&naive, p, ph);
                    naive_ms += (get_time_sec() - t0) * 1000.0;
                    t0 = get_time_sec();
                    early_ingest_reconciled(&rec, p, ph);
                    rec_ms += (get_time_sec() - t0) * 1000.0;
                } else {
                    double t0 = get_time_sec();
                    early_ingest_and_eval(&naive, p, true_s);
                    naive_ms += (get_time_sec() - t0) * 1000.0;
                    t0 = get_time_sec();
                    early_ingest_reconciled(&rec, p, true_s);
                    rec_ms += (get_time_sec() - t0) * 1000.0;
                }

                /* Deliver any delayed packets scheduled for `ts` */
                for (uint32_t di = 0; di < ndel; ) {
                    if (deliver_at[di] == ts) {
                        double t0 = get_time_sec();
                        /* Naive appends late sample as if it were current */
                        early_ingest_and_eval(&naive, p, delayed[di]);
                        naive_ms += (get_time_sec() - t0) * 1000.0;
                        t0 = get_time_sec();
                        /* Reconciled patches the historical slot and updates running sums */
                        early_ingest_reconciled(&rec, p, delayed[di]);
                        rec_ms += (get_time_sec() - t0) * 1000.0;
                        ndel--;
                        delayed[di] = delayed[ndel];
                        deliver_at[di] = deliver_at[ndel];
                    } else {
                        di++;
                    }
                }

                EvalResult nres = early_query_alert(&naive, p);
                EvalResult rres = early_query_alert(&rec, p);
                total_evals++;
                if (nres.alert_level != gres.alert_level) naive_mismatch++;
                if (rres.alert_level != gres.alert_level) rec_mismatch++;
                naive_mae_sum += fabs((double)nres.risk - (double)gres.risk);
                rec_mae_sum += fabs((double)rres.risk - (double)gres.risk);
            }
        }

        double nm_pct = 100.0 * (double)naive_mismatch / (double)total_evals;
        double rm_pct = 100.0 * (double)rec_mismatch / (double)total_evals;
        double n_mae = naive_mae_sum / (double)total_evals;
        double r_mae = rec_mae_sum / (double)total_evals;

        fprintf(fp, "ooo,naive_early,%u,%u,%.2f,%.3f,%llu,%llu,%.4f,%.6f\n",
                oP, oW, lp * 100.0, naive_ms,
                (unsigned long long)naive_mismatch, (unsigned long long)total_evals, nm_pct, n_mae);
        fprintf(fp, "ooo,reconciled_early,%u,%u,%.2f,%.3f,%llu,%llu,%.4f,%.6f\n",
                oP, oW, lp * 100.0, rec_ms,
                (unsigned long long)rec_mismatch, (unsigned long long)total_evals, rm_pct, r_mae);
        printf("  [ooo] late=%4.1f%%  naive_mismatch=%llu (%.3f%%, mae=%.4f)  reconciled_mismatch=%llu (%.3f%%, mae=%.4f)\n",
               lp * 100.0,
               (unsigned long long)naive_mismatch, nm_pct, n_mae,
               (unsigned long long)rec_mismatch, rm_pct, r_mae);

        early_free(&rec);
        early_free(&naive);
        late_free(&gt);
    }

    free(bases);
    fclose(fp);
    printf("=== Tradeoffs complete: %s ===\n", out_path);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: medical_bench <window_scaling|patient_point|tradeoffs> ...\n");
        return 1;
    }
    if (strcmp(argv[1], "window_scaling") == 0) {
        if (argc != 3) { fprintf(stderr, "Usage: medical_bench window_scaling <out_csv>\n"); return 1; }
        run_window_scaling(argv[2]);
    } else if (strcmp(argv[1], "patient_point") == 0) {
        if (argc != 6) {
            fprintf(stderr, "Usage: medical_bench patient_point <late|early> <P> <W> <out_csv>\n");
            return 1;
        }
        run_patient_point(argv[2], (uint32_t)strtoul(argv[3], NULL, 10),
                          (uint32_t)strtoul(argv[4], NULL, 10), argv[5]);
    } else if (strcmp(argv[1], "tradeoffs") == 0) {
        if (argc != 3) { fprintf(stderr, "Usage: medical_bench tradeoffs <out_csv>\n"); return 1; }
        run_tradeoffs(argv[2]);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}
