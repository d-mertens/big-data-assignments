#include "monitoring_engines.h"

static void fail(const char *msg) {
    fprintf(stderr, "VERIFICATION FAILED: %s\n", msg);
    exit(1);
}

int main(void) {
    int checks = 0;
    const uint32_t ws[] = {10, 60, 300};
    const uint32_t ps[] = {1, 10, 100};

    /* 1. Exact equivalence between Late Binding and Early Binding */
    for (size_t wi = 0; wi < 3; wi++) {
        uint32_t W = ws[wi];
        for (size_t pi = 0; pi < 3; pi++) {
            uint32_t P = ps[pi];
            LateEngine le = late_create(P, W, W);
            EarlyEngine ee = early_create(P, W, W);
            PatientBaseline *bases = (PatientBaseline *)xmalloc((size_t)P * sizeof(PatientBaseline));
            for (uint32_t p = 0; p < P; p++) {
                bases[p] = init_patient_baseline(p);
            }

            float max_diff = 0.0f;
            for (uint32_t ts = 1; ts <= 500; ts++) {
                for (uint32_t p = 0; p < P; p++) {
                    VitalSample s = generate_sample(p, ts, &bases[p]);
                    EvalResult rl = late_ingest_and_eval(&le, p, s);
                    EvalResult re = early_ingest_and_eval(&ee, p, s);
                    if (rl.alert_level != re.alert_level) {
                        fprintf(stderr, "Mismatch P=%u W=%u ts=%u pid=%u: late=%u early=%u\n",
                                P, W, ts, p, rl.alert_level, re.alert_level);
                        fail("alert_level mismatch between late and early engines");
                    }
                    float diff = fabsf(rl.risk - re.risk);
                    if (diff > max_diff) max_diff = diff;
                }
            }
            if (max_diff > 1e-3f) {
                fprintf(stderr, "Risk drift P=%u W=%u: max_diff=%f\n", P, W, max_diff);
                fail("risk numerical drift exceeded 1e-3");
            }
            checks++;

            /* Check query_alert equivalence */
            for (uint32_t p = 0; p < P; p++) {
                EvalResult ql = late_query_alert(&le, p);
                EvalResult qe = early_query_alert(&ee, p);
                if (ql.alert_level != qe.alert_level || fabsf(ql.risk - qe.risk) > 1e-3f) {
                    fail("query_alert mismatch");
                }
            }
            checks++;

            free(bases);
            early_free(&ee);
            late_free(&le);
        }
    }

    /* 2. Window rule-change rebuild equivalence (300 -> 60 and 60 -> 300) */
    {
        uint32_t P = 25, cap_W = 300;
        LateEngine le = late_create(P, cap_W, 300);
        EarlyEngine ee = early_create(P, cap_W, 300);
        PatientBaseline bases[25];
        for (uint32_t p = 0; p < P; p++) bases[p] = init_patient_baseline(p + 100);
        for (uint32_t ts = 1; ts <= 400; ts++) {
            for (uint32_t p = 0; p < P; p++) {
                VitalSample s = generate_sample(p + 100, ts, &bases[p]);
                late_ingest_and_eval(&le, p, s);
                early_ingest_and_eval(&ee, p, s);
            }
        }
        late_change_window(&le, 60);
        early_rebuild_window(&ee, 60);
        for (uint32_t p = 0; p < P; p++) {
            EvalResult ql = late_query_alert(&le, p);
            EvalResult qe = early_query_alert(&ee, p);
            if (ql.alert_level != qe.alert_level || fabsf(ql.risk - qe.risk) > 1e-3f) {
                fail("rebuild 300->60 mismatch");
            }
        }
        checks++;

        late_change_window(&le, 300);
        early_rebuild_window(&ee, 300);
        for (uint32_t p = 0; p < P; p++) {
            EvalResult ql = late_query_alert(&le, p);
            EvalResult qe = early_query_alert(&ee, p);
            if (ql.alert_level != qe.alert_level || fabsf(ql.risk - qe.risk) > 1e-3f) {
                fail("rebuild 60->300 mismatch");
            }
        }
        checks++;

        early_free(&ee);
        late_free(&le);
    }

    /* 3. Reconciled Early Binding on in-window out-of-order updates */
    {
        uint32_t P = 10, W = 60;
        LateEngine gt = late_create(P, W, W);
        EarlyEngine rec = early_create(P, W, W);
        PatientBaseline bases[10];
        for (uint32_t p = 0; p < P; p++) bases[p] = init_patient_baseline(p + 500);

        for (uint32_t ts = 1; ts <= 120; ts++) {
            for (uint32_t p = 0; p < P; p++) {
                VitalSample s = generate_sample(p + 500, ts, &bases[p]);
                late_ingest_and_eval(&gt, p, s);
                /* Feed a placeholder for ts == 100 and overwrite with true value later */
                if (ts == 100) {
                    VitalSample placeholder = s;
                    placeholder.hr = bases[p].base_hr;
                    placeholder.spo2 = bases[p].base_spo2;
                    placeholder.sbp = bases[p].base_sbp;
                    early_ingest_reconciled(&rec, p, placeholder);
                } else {
                    early_ingest_reconciled(&rec, p, s);
                }
            }
        }
        /* Arrive 20s late (inside W=60) */
        for (uint32_t p = 0; p < P; p++) {
            VitalSample late_s = generate_sample(p + 500, 100, &bases[p]);
            EvalResult er = early_ingest_reconciled(&rec, p, late_s);
            EvalResult gr = late_query_alert(&gt, p);
            if (er.alert_level != gr.alert_level || fabsf(er.risk - gr.risk) > 1e-3f) {
                fail("reconciled out-of-order update mismatch");
            }
        }
        checks++;

        early_free(&rec);
        late_free(&gt);
    }

    printf("VERIFICATION PASSED: %d checks succeeded.\n", checks);
    return 0;
}
