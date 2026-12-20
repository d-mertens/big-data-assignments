# Voluntary Task 1 — Big-O Notation (Variant 2: Scaling Limits in Practice)

Empirical study of the maximum feasible input size $n_{\max}$ across fixed time budgets ($0.1\,\text{s}$, $1.0\,\text{s}$, $5.0\,\text{s}$) for three sorting algorithms in Java:

- **LSD Radix Sort** (4-pass, base 256) — $O(n)$ time, $\Theta(n)$ auxiliary space
- **Merge Sort** (top-down, single scratch buffer) — $O(n \log n)$ time, $\Theta(n)$ auxiliary space
- **Insertion Sort** (in-place) — $O(n^2)$ avg/worst, $\Theta(n)$ best, $O(1)$ auxiliary space

**Report:** [BigO_Report_DennisMertens.pdf](report/BigO_Report_DennisMertens.pdf) (4 pages)

---

## Key Results ($n_{\max}$ on Random 32-bit `int[]`, Apple M4 / OpenJDK 11.0.25)

| Algorithm | $0.1\,\text{s}$ | $1.0\,\text{s}$ | $5.0\,\text{s}$ | Empirical Slope ($R^2$) |
| :--- | ---: | ---: | ---: | :---: |
| **LSD Radix Sort** — $O(n)$ | `28,049,408` | `266,338,304` | `450,000,000`* (`1.64 s`, `5.16 GB`) | `1.035` (`0.9979`) |
| **Merge Sort** — $O(n \log n)$ | `1,343,488` | `11,796,480` | `54,525,952` (`4.99 s`, `632 MB`) | `1.065` (`0.99999`) |
| **Insertion Sort** — $O(n^2)$ | `49,664` | `155,648` | `352,256` (`4.99 s`, `44 MB`) | `2.002` (`0.99999`) |

*\*Hit the configured `450M` element memory safety cap before exhausting the `5.0 s` time budget.*

---

## Directory Structure

```text
voluntary-tasks/big-o/
├── src/
│   ├── SortingAlgorithms.java   # Timed + separate counted implementations
│   ├── Verify.java              # 204 correctness & op-count identity checks
│   ├── ScalingBenchmark.java    # System.nanoTime() harness (scaling, cases, JIT, opcounts)
│   └── Makefile                 # Java build rules
├── scripts/
│   ├── run_benchmarks.py        # Full orchestrator (supports `--only cases`)
│   └── analyze_and_plot.py      # Summary CSVs & 300-DPI report figures
├── data/
│   ├── raw/                     # Raw CSVs + environment.json
│   └── processed/               # Derived comparison & summary CSVs
├── report/
│   ├── BigO_Report_DennisMertens.tex
│   ├── BigO_Report_DennisMertens.pdf
│   └── figures/                 # Generated PNG plots
└── Makefile
```

---

## Reproduce

```bash
make all        # Compile Java sources
make verify     # Run 204 correctness & operation-count checks
make benchmark  # Run full suite (scaling, isolated cases, opcounts, cold-vs-warm JIT)
make analyze    # Compute summary CSVs and regenerate figures
make report     # Compile LaTeX report to PDF (runs pdflatex twice)
make clean      # Remove compiled .class files and LaTeX auxiliary files
```
