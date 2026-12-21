# Voluntary Task 3: Monitoring and Performance Engineering (Case 2)

Architecture analysis and empirical C99 (`clang -O3`) prototype for Case 2, the Real-Time Medical Evaluation Platform:

- **Streaming engines:** Late Binding (`O(W)` full-window recomputation per event) vs. Early Binding (`O(1)` incremental updates using `double` running sums and a 72-byte materialized hot state per patient)
- **Workload:** 1 Hz simulated elderly telemetry (HR, SpO2, SBP) with ~0.25% acute/anomaly episodes, rolling z-score risk metric, and hard clinical threshold limits
- **Trade-off experiments:** Window scaling (`W = 60..3,600 s` at `P = 1,000`), isolated-process memory scaling (`P = 100..25,000` at `W = 900 s`), rule-change backfill cost (`O(P * W)`), and out-of-order arrival reconciliation (`0%, 1%, 5%, 10%` delayed by `5..30 s`)

**Report:** [CaseStudy_Report_DennisMertens.pdf](report/CaseStudy_Report_DennisMertens.pdf) (3 pages)

## Key Results (Apple M4, Apple Clang 21.0.0)

| Metric | Observation |
| :--- | :--- |
| Window scaling (`W = 3,600 s`, `P = 1,000`) | Late `6.81 us` p50 (`142k` events/s) vs. Early `0.02 us` p50 (`57.7M` events/s); `340.5x` latency, `406.0x` throughput |
| Alert lookup (`query_alert`) | Late `90-7,110 ns` (`W = 60..3,600 s`) vs. Early `<10 ns` (below batched timer resolution) |
| Hot memory (`P = 25,000`, `W = 900 s`) | `1.72 MiB` hot state (`72 B/patient`, fits in 16 MiB L2) vs. `343.32 MiB` raw window ring (`347.23 MiB` total Early RSS) |
| Rule-change rebuild (`P = 25,000`) | `12.78 ms` (`W = 300 s`), `49.89 ms` (`W = 900 s`), `96.36 ms` (`W = 1,800 s`) |
| Out-of-order (`10%` late, `P = 500`, `W = 300 s`) | Naive `162` mismatches (`0.0648%`) vs. reconciled `51` (`0.0204%`), `3.18x` reduction |

## Directory Structure

```text
voluntary-tasks/case-study/
├── src/
│   ├── medical_common.h          # Timing, RSS, PRNG, 1 Hz telemetry generator, risk evaluation
│   ├── monitoring_engines.h      # LateEngine O(W), EarlyEngine O(1), reconciled patch & rebuild
│   ├── verify_medical.c          # 21 correctness checks across alerts, rebuilds, and late packets
│   ├── medical_bench.c           # window_scaling, patient_point, and tradeoffs benchmark CLI
│   └── Makefile
├── scripts/
│   ├── run_benchmarks.py         # Orchestrator with isolated-process RSS runs
│   └── analyze_and_plot.py       # Summary CSVs & 300-DPI PNG figures
├── data/
│   ├── raw/                      # CSVs and environment.json
│   └── processed/                # Summary CSVs
├── report/
│   ├── CaseStudy_Report_DennisMertens.tex
│   ├── CaseStudy_Report_DennisMertens.pdf
│   └── figures/
└── Makefile
```

## Reproduce

```bash
make all        # Compile C99 binaries
make verify     # Run 21 correctness checks
make benchmark  # Run window scaling, isolated RSS, rebuild, and out-of-order suites
make analyze    # Compute summary CSVs and regenerate figures
make report     # Compile LaTeX report to PDF
make clean      # Remove binaries and LaTeX auxiliary files
```
