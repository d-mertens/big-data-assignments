# Voluntary Task 2: Graphs in Big Data (Variant 5, Task Scheduling and DAGs)

Empirical study in C99 (`clang -O3`) of topological sorting, graph storage layouts, and cycle detection across sparse and dense directed acyclic graphs (DAGs):

- **Algorithms:** Kahn's in-degree queue (BFS, tracking parallel execution stages) and iterative three-color DFS (with early exit and witness-cycle reconstruction)
- **Storage formats:** Compressed Sparse Row (CSR) and dynamically allocated linked adjacency list
- **Cycle experiments:** Count sweep (`k = 0, 1, 5, 25, 100, 500`) and topological placement sweep (early, middle, late) across 15 seeds per setting on `V = 200k, d = 8`

**Report:** [Graphs_Report_DennisMertens.pdf](report/Graphs_Report_DennisMertens.pdf) (4 pages)

## Key Results (Apple M4, Apple Clang 21.0.0)

| Metric | Observation |
| :--- | :--- |
| Dense scaling (`p = 0.05..0.50`, `V` up to `8k`) | `b = 1.85-1.98` (DFS), `2.09-2.35` (Kahn) vs. `V` |
| Sparse scaling (`d = 4, 16`, `V` up to `500k`) | `b = 1.24-1.33` vs. `V` (per-vertex arrays spill past L1d) |
| Storage overhead (AdjList / CSR) | `3.67-3.99x` struct bytes; `2.65-3.84x` peak RSS; `1.21-4.25x` slower |
| Cycle detection (`120` cyclic, `15` acyclic trials) | `100%` detected, `0%` false positives; DFS up to `743x` faster (`k = 500`) |

## Directory Structure

```text
voluntary-tasks/graphs/
├── src/
│   ├── graph_common.h        # Timing, RSS, PRNG, CSR & AdjList, DAG & cycle generators
│   ├── topo_algorithms.h     # Kahn & iterative 3-color DFS (CSR & AdjList) + validators
│   ├── verify_graphs.c       # 151 correctness & cycle-detection checks
│   ├── graph_bench.c         # Example, scaling_csr, storage_point, and cycles modes
│   └── Makefile
├── scripts/
│   ├── run_benchmarks.py     # Orchestrator with isolated-process RSS runs
│   └── analyze_and_plot.py   # Summary CSVs & 300-DPI PNG figures
├── data/
│   ├── raw/                  # CSVs, example_schedule.txt, environment.json
│   └── processed/            # Summary CSVs
├── report/
│   ├── Graphs_Report_DennisMertens.tex
│   ├── Graphs_Report_DennisMertens.pdf
│   └── figures/
└── Makefile
```

## Reproduce

```bash
make all        # Compile C99 binaries
make verify     # Run 151 correctness & cycle-detection checks
make benchmark  # Run example, scaling, storage (isolated RSS), and cycle suites
make analyze    # Compute summary CSVs and regenerate figures
make report     # Compile LaTeX report to PDF
make clean      # Remove binaries and LaTeX auxiliary files
```
