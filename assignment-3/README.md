# Assignment 3: Parallel Matrix Multiplication and SIMD Vectorization

**Author:** Dennis Mertens  
**Course:** Big Data (2026–2027)  
**GitHub Repository:** [https://github.com/d-mertens/big-data-assignments](https://github.com/d-mertens/big-data-assignments)

---

## Overview

This directory contains the complete implementation, automated verification suite, benchmarking harness, statistical analysis and research report for **Individual Assignment 3**:

- **Shared-Memory Multi-Threading:** Implements 1D block row-partitioning using native POSIX threads (`pthreads`), providing lock-free, race-free parallel scaling without false sharing.
- **SIMD Vectorization:** Implements 128-bit ARM NEON vectorization (`<arm_neon.h>`, `float64x2_t`, `vfmaq_f64`), unrolled by 4 elements with fused multiply-accumulate operations.
- **Architectural Investigation on Apple M4 (10 Cores):**
  - **Single-Thread Overhead ($p=1$):** Confirms thread creation/join overhead is $<1\%$.
  - **P-Core Scaling ($p \le 4$):** Demonstrates high parallel efficiency ($E \approx 0.74 - 0.85$) across the 4 fast Performance cores.
  - **Core Heterogeneity Knee ($p = 6 \dots 10$):** Demonstrates Amdahl's Law as workloads spill onto the 6 slower Efficiency cores ($E \approx 0.40$).
  - **Oversubscription Penalty ($p > 10$):** Identifies a 22% runtime penalty due to thread contention and context-switching.
  - **Memory Wall ($n=4096$):** Shows memory bandwidth saturation when working set size (402 MB) exceeds the 16 MB shared L2 cache.

---

## Directory Layout

```text
assignment-3/
├── src/
│   ├── matrix_common.h          # Aligned memory allocation, LCG generation, timing and RSS
│   ├── simd_neon.h              # NEON vector kernel
│   ├── sequential.c             # Sequential baseline (Scalar and NEON builds)
│   ├── parallel_pthreads.c      # Parallel multi-threaded kernel (Scalar and NEON builds)
│   ├── verify_parallel.c        # Verification tests (2x2, identity, random matrices)
│   └── Makefile                 # Builds all targets
├── scripts/
│   ├── run_benchmarks.py        # Benchmark (10 repetitions + 3 warmups)
│   └── analyze_and_plot.py      # Statistics (median, IQR) and 4 figures
├── data/
│   ├── raw/
│   │   └── parallel_benchmarks.csv   # Raw dataset
│   └── processed/
│       └── parallel_summary.csv      # Processed summary with speedup and efficiency metrics
├── report/
│   ├── Assignment03_Report.tex  
│   ├── Assignment03_Report.pdf  
│   └── figures/                 # The 4 figures from the report
├── Makefile                     # Makefile (all, verify, benchmark, analyze, report, clean)
└── README.md                    # Reproduction and documentation
```

---

## Quick Start & Reproduction

### 1. Build and Run Verification Suite

```bash
make verify
```

Runs test cases verifying numerical accuracy across all thread counts ($p \in [1, 16]$) against sequential baseline output ($\epsilon < 10^{-11}$).

### 2. Execute Benchmark Suite

```bash
make benchmark
```

Benchmarks sizes $n \in \{256, 512, 1024, 1536, 2048, 4096\}$ across thread counts $p \in \{1, 2, 4, 6, 8, 10, 12, 16\}$ for both scalar and vectorized builds (10 repetitions + 3 warm-ups). Results are saved to `data/raw/parallel_benchmarks.csv`.

### 3. Generate Analysis Tables and IEEE Plots

```bash
make analyze
```

Outputs:

- `data/processed/parallel_summary.csv`
- `report/figures/fig1_strong_scaling_speedup.png`
- `report/figures/fig2_parallel_efficiency.png`
- `report/figures/fig3_vectorization_impact.png`
- `report/figures/fig4_execution_time_scaling.png`

### 4. Compile Research Report

```bash
make report
```

Generates `report/Assignment03_Report.pdf` and copies the deliverable to the repository root: `../Assignment03_Report_DennisMertens.pdf`.
