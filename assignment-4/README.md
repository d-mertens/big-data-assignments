# Assignment 4: Multi-Node Distributed Matrix Multiplication

**Author:** Dennis Mertens  
**Course:** Big Data (2026–2027) — ULPGC  
**GitHub Repository:** [https://github.com/d-mertens/big-data-assignments](https://github.com/d-mertens/big-data-assignments)

---

## Overview

This directory contains the multi-node OpenMPI implementation, Azure provisioning/teardown scripts, verification suite, benchmark harness, analysis pipeline, and research report for **Individual Assignment 4**:

- **Cluster Infrastructure:** 3 homogeneous Azure Ubuntu 24.04 VMs (`Standard_B2s_v2`: 2 vCPUs, 8 GiB RAM per VM = **6 vCPUs, 24 GiB RAM total**) deployed in `spaincentral` over a private Azure VNet (`10.42.1.0/24`).
- **Distributed Algorithm:** 1D Row-Block Decomposition using OpenMPI (`MPI_Scatterv` for strips of $A$, `MPI_Bcast` for $B$, independent local compute, and `MPI_Gatherv` for strips of $C$).
- **Orthogonal Vectorization:** Evaluates both **Scalar** (`-fno-vectorize` / `-fno-tree-vectorize`) and architecture-portable **SIMD** (`256-bit AVX2+FMA` on x86-64 / `128-bit ARM NEON` on ARM64).
- **Controlled Experimental Protocol:** 10 measured repetitions + 3 warm-up runs per configuration, 300 s timeout budget, non-overlapping phase breakdown (`transfer`, `compute`, `collect`, `end_to_end`), inter-node network ping-pong microbenchmark, Node-0 sequential & POSIX-thread baselines, strong scaling, and cubic-work weak scaling ($n(P) \propto P^{1/3}$).

---

## Directory Layout

```text
assignment-4/
├── src/
│   ├── mpi_common.h             # Aligned memory, 64-bit LCG, timers, RSS, scalar kernels
│   ├── simd_portable.h          # AVX2+FMA (x86-64) & ARM NEON (ARM64) kernels
│   ├── dist_matmul_mpi.c        # 1D row-block OpenMPI multiplication + phase timing & RSS
│   ├── net_bench_mpi.c          # Inter-node MPI ping-pong latency & bandwidth benchmark
│   ├── baselines_node0.c        # Node-0 A1 i-j-k, A3 seq i-k-j & POSIX pthreads baselines
│   ├── verify_mpi.c             # Distributed correctness test suite
│   └── Makefile                 # Clang / GCC build
├── infra/
│   ├── provision_azure.sh       # Provisions 3x Standard_B2s_v2 VMs in spaincentral + builds code
│   └── teardown_azure.sh        # Deletes rg-bigdata-a4 resource group
├── scripts/
│   ├── run_benchmarks.py        # Multi-node benchmark orchestrator
│   └── analyze_and_plot.py      # Creation of analysis & 4 figures
├── data/
│   ├── raw/                     # Cluster hardware info, network ping-pong, raw scaling CSVs
│   └── processed/               # Median, IQR, speedup, efficiency, communication summaries
├── report/
│   ├── Assignment04_Report.tex  # Report
│   └── figures/                 # Figures
├── Makefile                     # Assignment 4 targets (all, verify, benchmark, analyze, report)
└── README.md
```

---

## Reproduction Workflow

### 1. Provision Azure 3-Node Cluster (Run from local machine)

```bash
./assignment-4/infra/provision_azure.sh
```

This creates `rg-bigdata-a4` in `spaincentral`, launches `node0`, `node1`, `node2` (`Standard_B2s_v2`), installs `build-essential` and OpenMPI, compiles all binaries on every node, and runs `verify_mpi`.

### 2. Run Multi-Node Verification & Benchmarks (On `node0`)

```bash
source assignment-4/infra/cluster_env.sh
ssh -i "$KEY_PATH" "${ADMIN_USER}@${NODE0_PUB}" \
  "mpirun --hostfile ~/assignment-4/hostfile --map-by ppr:1:node -np 3 ~/assignment-4/src/verify_mpi && python3 ~/assignment-4/scripts/run_benchmarks.py --hostfile ~/assignment-4/hostfile"
```

### 3. Pull Raw Data Back & Tear Down Azure Immediately

```bash
scp -i "$KEY_PATH" -r "${ADMIN_USER}@${NODE0_PUB}:~/assignment-4/data/raw/*" assignment-4/data/raw/
./assignment-4/infra/teardown_azure.sh
```

### 4. Analyze Results & Compile IEEE Report

```bash
make -C assignment-4 analyze
make -C assignment-4 report
```

Generates processed CSVs, 4 figures in `assignment-4/report/figures/`, and `Assignment04_Report_DennisMertens.pdf`.
