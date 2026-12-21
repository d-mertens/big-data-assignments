# Big Data Individual Assignments — Matrix Multiplication

**Author:** Dennis Mertens  
**Course:** Big Data (2026–2027)
**Repository:** [https://github.com/d-mertens/big-data-assignments](https://github.com/d-mertens/big-data-assignments)

---

## Assignments Overview

| Assignment | Focus | Report | Details |
| :--- | :--- | :--- | :--- |
| **Assignment 1** | Basic Matrix Multiplication (C, Java, Python) | [Report PDF](Assignment01_Report_DennisMertens.pdf) | [assignment-1/README.md](assignment-1/README.md) |
| **Assignment 2** | Loop Reordering, Cache Tiling & Sparse CSR SpGEMM | [Report PDF](Assignment02_Report_DennisMertens.pdf) | [assignment-2/README.md](assignment-2/README.md) |
| **Assignment 3** | POSIX Threads & ARM NEON SIMD Vectorization (Apple M4) | [Report PDF](Assignment03_Report_DennisMertens.pdf) | [assignment-3/README.md](assignment-3/README.md) |
| **Assignment 4** | Multi-Node Distributed OpenMPI & AVX2+FMA (Azure Cluster) | [Report PDF](Assignment04_Report_DennisMertens.pdf) | [assignment-4/README.md](assignment-4/README.md) |

---

## Voluntary Tasks

| Task | Focus | Report | Details |
| :--- | :--- | :--- | :--- |
| **Big-O Notation (Variant 2)** | Scaling Limits in Practice: Radix, Merge & Insertion Sort (Java) | [Report PDF](voluntary-tasks/big-o/report/BigO_Report_DennisMertens.pdf) | [voluntary-tasks/big-o/README.md](voluntary-tasks/big-o/README.md) |
| **Graphs in Big Data (Variant 5)** | Task Scheduling & DAGs: Kahn vs. DFS, CSR vs. AdjList, Cycles (C99) | [Report PDF](voluntary-tasks/graphs/report/Graphs_Report_DennisMertens.pdf) | [voluntary-tasks/graphs/README.md](voluntary-tasks/graphs/README.md) |
| **Monitoring Case Study (Case 2)** | Real-Time Medical Platform: Early vs. Late Binding, State Storage (C99) | [Report PDF](voluntary-tasks/case-study/report/CaseStudy_Report_DennisMertens.pdf) | [voluntary-tasks/case-study/README.md](voluntary-tasks/case-study/README.md) |

---

## Repository Structure

```text
big-data-assignments/
├── assignment-1/                          # Assignment 1: Basic Matrix Multiplication
│   ├── src/                               # Implementations in C, Java, and Python
│   ├── scripts/                           # Benchmarking, verification, and plotting scripts
│   ├── data/                              # Raw data and summary metrics
│   ├── report/                            # Research report (LaTeX source, markdown, figures)
│   ├── Makefile                           # Assignment 1 build and test
│   └── README.md                          # Assignment 1 reproduction guide
│
├── assignment-2/                          # Assignment 2: Optimized Approaches & Sparse Matrices
│   ├── src/
│   │   ├── dense_opt/                     # Baseline i-j-k, reordered i-k-j, and cache blocking
│   │   └── sparse/                        # Compressed Sparse Row (CSR) and SpGEMM
│   ├── scripts/                           # Sparsity generators, benchmark harnesses and plots
│   ├── data/                              # Raw data and processed summaries
│   ├── report/                            # Assignment 2 research report and figures
│   ├── Makefile                           # Assignment 2 build and test
│   └── README.md                          # Assignment 2 reproduction guide
│
├── assignment-3/                          # Assignment 3: Shared-Memory Pthreads & ARM NEON SIMD
│   ├── src/                               # Sequential & Pthreads C kernels with ARM NEON SIMD
│   ├── scripts/                           # Benchmark harness and statistical/figure pipeline
│   ├── data/                              # Raw benchmark runs and processed summaries
│   ├── report/                            # Assignment 3 research report and figures
│   ├── Makefile                           # Assignment 3 build and test
│   └── README.md                          # Assignment 3 reproduction guide
│
├── assignment-4/                          # Assignment 4: Multi-Node Distributed MPI & AVX2 SIMD
│   ├── src/                               # OpenMPI row-block C kernels, ping-pong & baselines
│   ├── infra/                             # Azure VM provisioning & teardown scripts
│   ├── scripts/                           # Multi-node benchmark orchestrator & plotting scripts
│   ├── data/                              # Azure cluster hardware, network & scaling CSVs
│   ├── report/                            # Assignment 4 research report and figures
│   ├── Makefile                           # Assignment 4 build, verify, analyze & report
│   └── README.md                          # Assignment 4 reproduction guide
│
├── voluntary-tasks/                       # Optional voluntary course tasks
│   ├── big-o/                             # Big-O Variant 2: Scaling Limits in Practice (Java)
│   │   ├── src/                           # Sorting kernels, verifier, System.nanoTime() harness
│   │   ├── scripts/                       # Benchmark orchestrator & plotting scripts
│   │   ├── data/                          # Raw & processed CSVs + environment metadata
│   │   ├── report/                        # Concise 4-page LaTeX report & figures
│   │   ├── Makefile                       # Build, verify, benchmark, analyze & report
│   │   └── README.md                      # Reproduction guide
│   ├── graphs/                            # Graphs Variant 5: Task Scheduling & DAGs (C99)
│   │   ├── src/                           # CSR/AdjList, Kahn & DFS, verifier, benchmark CLI
│   │   ├── scripts/                       # Benchmark orchestrator & plotting scripts
│   │   ├── data/                          # Raw & processed CSVs, example & environment metadata
│   │   ├── report/                        # Concise 4-page LaTeX report & figures
│   │   ├── Makefile                       # Build, verify, benchmark, analyze & report
│   │   └── README.md                      # Reproduction guide
│   └── case-study/                        # Case Study 2: Real-Time Medical Evaluation Platform (C99)
│       ├── src/                           # Late/Early engines, verifier, benchmark CLI
│       ├── scripts/                       # Benchmark orchestrator & plotting scripts
│       ├── data/                          # Raw & processed CSVs + environment metadata
│       ├── report/                        # Concise 3-page LaTeX report & figures
│       ├── Makefile                       # Build, verify, benchmark, analyze & report
│       └── README.md                      # Reproduction guide
│
├── Assignment01_Report_DennisMertens.pdf  # Submitted report for Assignment 1
├── Assignment02_Report_DennisMertens.pdf  # Submitted report for Assignment 2
├── Assignment03_Report_DennisMertens.pdf  # Submitted report for Assignment 3
├── Assignment04_Report_DennisMertens.pdf  # Submitted report for Assignment 4
├── Makefile                               # Top-level build across assignments
├── requirements.txt                       # Shared Python dependencies
└── .gitignore
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build & Verify Locally

```bash
make all          # Build Assignments 1–4
make verify-a1    # Verify Assignment 1 (C & Java)
make verify-a2    # Verify Assignment 2 (Dense & Sparse C)
make verify-a3    # Verify Assignment 3 (Pthreads & SIMD)
make verify-a4    # Verify Assignment 4 (Local OpenMPI correctness tests)
make v-bigo          # Build Voluntary Task 1 (Big-O Notation, Java)
make verify-v-bigo   # Verify Voluntary Task 1 (Big-O correctness & op counts)
make v-graphs             # Build Voluntary Task 2 (Graphs in Big Data, C99)
make verify-v-graphs      # Verify Voluntary Task 2 (DAG sort & cycle detection)
make v-case-study         # Build Voluntary Task 3 (Case Study 2, C99)
make verify-v-case-study  # Verify Voluntary Task 3 (Early vs. Late binding checks)
make clean        # Remove build artifacts across all assignments
```

For full multi-node Azure cluster provisioning, distributed benchmarking, and teardown for Assignment 4, see [assignment-4/README.md](assignment-4/README.md).

---

## Detailed Guides

Detailed reproduction instructions, hardware/environment specifications, and analyses are documented inside each assignment's subfolder:

- [Assignment 1 README](assignment-1/README.md)
- [Assignment 2 README](assignment-2/README.md)
- [Assignment 3 README](assignment-3/README.md)
- [Assignment 4 README](assignment-4/README.md)
- [Voluntary Task 1 — Big-O Notation README](voluntary-tasks/big-o/README.md)
- [Voluntary Task 2 — Graphs in Big Data README](voluntary-tasks/graphs/README.md)
- [Voluntary Task 3 — Monitoring Case Study 2 README](voluntary-tasks/case-study/README.md)
