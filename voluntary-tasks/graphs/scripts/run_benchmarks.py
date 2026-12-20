#!/usr/bin/env python3
"""
Orchestrates the Graphs Variant 5 benchmark suite:
  1. Verifies correctness across CSR, AdjList, acyclic DAGs, and cycles
  2. Saves host & compiler metadata (data/raw/environment.json)
  3. Prints concrete 8-task ETL scheduling example (data/raw/example_schedule.txt)
  4. Runs sparse & dense CSR scaling sweep (data/raw/scaling_csr.csv)
  5. Runs isolated-process CSR vs. Linked Adjacency List storage comparison
     (data/raw/storage_comparison.csv)
  6. Runs cycle count & placement sweeps (data/raw/cycle_detection.csv)
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RAW_DIR = ROOT / "data" / "raw"
BENCH_BIN = SRC_DIR / "graph_bench"
VERIFY_BIN = SRC_DIR / "verify_graphs"

STORAGE_CONFIGS = [
    ("sparse", "16.0", [10_000, 50_000, 100_000, 250_000, 500_000]),
    ("dense", "0.25", [500, 1_000, 2_000, 4_000, 8_000]),
]


def run_cmd(cmd: list[str], desc: str, capture_to: Path | None = None) -> None:
    print(f"\n==> {desc}: {' '.join(cmd)}", flush=True)
    if capture_to is not None:
        res = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            sys.exit(res.returncode)
        capture_to.write_text(res.stdout)
        print(res.stdout, end="", flush=True)
    else:
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            print(f"ERROR: {desc} failed with exit code {res.returncode}", file=sys.stderr)
            sys.exit(res.returncode)


def capture_sysctl(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def capture_environment() -> None:
    try:
        cc_ver = subprocess.check_output(["clang", "--version"], text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
    except Exception:
        cc_ver = "unknown"

    mem_bytes_str = capture_sysctl("hw.memsize")
    try:
        mem_gib = round(int(mem_bytes_str) / (1024 ** 3), 2)
    except ValueError:
        mem_gib = None

    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": capture_sysctl("machdep.cpu.brand_string"),
        "ncpu_total": capture_sysctl("hw.ncpu"),
        "p_cores": capture_sysctl("hw.perflevel0.physicalcpu"),
        "p_core_l1d_bytes": capture_sysctl("hw.perflevel0.l1dcachesize"),
        "p_core_l2_bytes": capture_sysctl("hw.perflevel0.l2cachesize"),
        "e_cores": capture_sysctl("hw.perflevel1.physicalcpu"),
        "e_core_l1d_bytes": capture_sysctl("hw.perflevel1.l1dcachesize"),
        "e_core_l2_bytes": capture_sysctl("hw.perflevel1.l2cachesize"),
        "ram_gib": mem_gib,
        "compiler": cc_ver,
        "cflags": "-O3 -Wall -Wextra -std=c99",
        "python_version": sys.version.split()[0],
    }
    env_path = RAW_DIR / "environment.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")
    print(f"==> Wrote environment metadata to {env_path}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    run_cmd([str(VERIFY_BIN)], "Verification gate")
    capture_environment()

    run_cmd(
        [str(BENCH_BIN), "example"],
        "Concrete 8-task ETL scheduling example",
        capture_to=RAW_DIR / "example_schedule.txt",
    )

    run_cmd(
        [str(BENCH_BIN), "scaling_csr", str(RAW_DIR / "scaling_csr.csv")],
        "Sparse & dense CSR scaling sweep",
    )

    storage_csv = RAW_DIR / "storage_comparison.csv"
    if storage_csv.exists():
        storage_csv.unlink()
    for regime, param, vs in STORAGE_CONFIGS:
        for V in vs:
            for rep in ["csr", "adjlist"]:
                run_cmd(
                    [str(BENCH_BIN), "storage_point", regime, param, str(V), rep, str(storage_csv)],
                    f"Isolated storage ({regime}, param={param}, V={V}, {rep})",
                )

    run_cmd(
        [str(BENCH_BIN), "cycles", str(RAW_DIR / "cycle_detection.csv")],
        "Cycle count & placement sweeps",
    )

    print("\n==> All Graphs Variant 5 benchmarks finished successfully.")


if __name__ == "__main__":
    main()
