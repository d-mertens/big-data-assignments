"""
Runs the benchmark:
- Sequential Baseline: Scalar vs Vectorized (ARM NEON)
- Parallel Implementation: Scalar vs Vectorized across thread counts [1, 2, 4, 6, 8, 10, 12, 16]
- Matrix Sizes: [256, 512, 1024, 1536, 2048, 4096]
- Protocol: 10 measured repetitions + 3 warm-up runs
- Metrics: runtime (sec), peak RSS (KB), checksum
"""

import os
import sys
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"

MATRIX_SIZES = [256, 512, 1024, 1536, 2048, 4096]
THREAD_COUNTS = [1, 2, 4, 6, 8, 10, 12, 16]
REPETITIONS = 10
WARMUPS = 3

def build_binaries():
    print("[*] Compiling C binaries in assignment-3/src...")
    subprocess.run(["make", "-C", str(SRC_DIR), "clean"], check=True)
    subprocess.run(["make", "-C", str(SRC_DIR), "all"], check=True)
    print("[✓] All binaries built successfully.\n")

def run_benchmarks():
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_file = DATA_RAW_DIR / "parallel_benchmarks.csv"

    print("=================================================================")
    print(" Assignment 3 Benchmarking Suite: Parallel Scaling & Vectorization")
    print("=================================================================")
    print(f" Output file:   {csv_file}")
    print(f" Matrix sizes:  {MATRIX_SIZES}")
    print(f" Thread counts: {THREAD_COUNTS}")
    print(f" Repetitions:   {REPETITIONS} (+ {WARMUPS} warmups)")
    print("=================================================================\n")

    seq_scalar_bin = SRC_DIR / "seq_scalar"
    seq_vector_bin = SRC_DIR / "seq_vector"
    par_scalar_bin = SRC_DIR / "par_scalar"
    par_vector_bin = SRC_DIR / "par_vector"

    for b in [seq_scalar_bin, seq_vector_bin, par_scalar_bin, par_vector_bin]:
        if not b.exists():
            raise FileNotFoundError(f"Binary not found: {b}. Run make first.")

    with open(csv_file, "w") as f:
        # Write CSV Header
        f.write("method,matrix_size,thread_count,rep_idx,is_warmup,runtime_sec,peak_rss_kb,checksum\n")
        f.flush()

        total_configs = len(MATRIX_SIZES) * (2 + 2 * len(THREAD_COUNTS))
        current_config = 0

        for n in MATRIX_SIZES:
            print(f"\n==========================================")
            print(f" Matrix Size N = {n}")
            print(f"==========================================")

            # 1. Sequential Scalar
            current_config += 1
            print(f"[{current_config}/{total_configs}] Running Sequential_Scalar (N={n}, p=1)...", end=" ", flush=True)
            t0 = time.time()
            cmd = [str(seq_scalar_bin), str(n), str(REPETITIONS), str(WARMUPS)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            for line in res.stdout.strip().splitlines():
                if line.strip():
                    f.write(line + "\n")
            f.flush()
            print(f"done ({time.time() - t0:.2f}s)")

            # 2. Sequential Vectorized
            current_config += 1
            print(f"[{current_config}/{total_configs}] Running Sequential_Vectorized (N={n}, p=1)...", end=" ", flush=True)
            t0 = time.time()
            cmd = [str(seq_vector_bin), str(n), str(REPETITIONS), str(WARMUPS)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            for line in res.stdout.strip().splitlines():
                if line.strip():
                    f.write(line + "\n")
            f.flush()
            print(f"done ({time.time() - t0:.2f}s)")

            # 3. Parallel Scalar across threads
            for p in THREAD_COUNTS:
                current_config += 1
                print(f"[{current_config}/{total_configs}] Running Parallel_Scalar (N={n}, p={p})...", end=" ", flush=True)
                t0 = time.time()
                cmd = [str(par_scalar_bin), str(n), str(p), str(REPETITIONS), str(WARMUPS)]
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                for line in res.stdout.strip().splitlines():
                    if line.strip():
                        f.write(line + "\n")
                f.flush()
                print(f"done ({time.time() - t0:.2f}s)")

            # 4. Parallel Vectorized across threads
            for p in THREAD_COUNTS:
                current_config += 1
                print(f"[{current_config}/{total_configs}] Running Parallel_Vectorized (N={n}, p={p})...", end=" ", flush=True)
                t0 = time.time()
                cmd = [str(par_vector_bin), str(n), str(p), str(REPETITIONS), str(WARMUPS)]
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                for line in res.stdout.strip().splitlines():
                    if line.strip():
                        f.write(line + "\n")
                f.flush()
                print(f"done ({time.time() - t0:.2f}s)")

    print(f"\n[✓] Benchmarking complete! Raw results saved to: {csv_file}")

if __name__ == "__main__":
    build_binaries()
    run_benchmarks()
