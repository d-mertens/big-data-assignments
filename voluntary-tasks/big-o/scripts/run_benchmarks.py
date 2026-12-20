#!/usr/bin/env python3
"""
Orchestrates the full Big-O Variant 2 benchmark suite:
  1. Verifies correctness & op-count identities (Verify)
  2. Records host & JVM metadata (data/raw/environment.json)
  3. Runs scaling sweep + multi-budget binary search (0.1 s, 1.0 s, 5.0 s)
  4. Runs best / average / worst case sensitivity + 0.1 s n_max
  5. Runs operation-count instrumentation (separate from timing)
  6. Runs cold-vs-warm JIT experiments in 3 fresh JVM processes
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "src" / "bin"
RAW_DIR = ROOT / "data" / "raw"
JAVA_FLAGS = ["-Xms1g", "-Xmx10g"]

JIT_CONFIGS = [
    ("radix", 2_000_000),
    ("merge", 500_000),
    ("insertion", 25_000),
]


def run_cmd(cmd: list[str], desc: str) -> None:
    print(f"\n==> {desc}: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"ERROR: {desc} failed with exit code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)


def capture_sysctl(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def capture_environment() -> None:
    try:
        java_ver = subprocess.check_output(["java", "-version"], text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        java_ver = "unknown"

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
        "java_version": java_ver,
        "jvm_flags": JAVA_FLAGS,
        "python_version": sys.version.split()[0],
    }
    env_path = RAW_DIR / "environment.json"
    env_path.write_text(json.dumps(env, indent=2) + "\n")
    print(f"==> Wrote environment metadata to {env_path}")


def run_isolated_cases(cp: str) -> None:
    cases_csv = RAW_DIR / "case_sensitivity.csv"
    if cases_csv.exists():
        cases_csv.unlink()
    for alg in ["radix", "merge", "insertion"]:
        for dist in ["sorted", "random", "reversed"]:
            run_cmd(
                ["java", *JAVA_FLAGS, "-cp", cp, "ScalingBenchmark", "cases_single",
                 alg, dist, str(cases_csv)],
                f"Case sensitivity ({alg}, {dist})",
            )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cp = str(BIN_DIR)
    only_cases = len(sys.argv) == 3 and sys.argv[1] == "--only" and sys.argv[2] == "cases"

    # 1. Verification gate
    run_cmd(["java", "-cp", cp, "Verify"], "Verification gate")

    if only_cases:
        run_isolated_cases(cp)
        print("\n==> Isolated case-sensitivity benchmarks finished successfully.")
        return

    # 2. Environment snapshot
    capture_environment()

    # 3. Scaling sweep + multi-budget binary search
    run_cmd(
        ["java", *JAVA_FLAGS, "-cp", cp, "ScalingBenchmark", "scaling",
         str(RAW_DIR / "scaling_sweep.csv"),
         str(RAW_DIR / "nmax_results.csv")],
        "Scaling sweep and n_max binary search",
    )

    # 4. Best / Average / Worst case sensitivity + 0.1 s n_max (fresh JVM per pair)
    run_isolated_cases(cp)

    # 5. Operation counts (separate from timed execution)
    run_cmd(
        ["java", *JAVA_FLAGS, "-cp", cp, "ScalingBenchmark", "opcounts",
         str(RAW_DIR / "op_counts.csv")],
        "Operation counting pass",
    )

    # 6. Cold-vs-warm JIT (fresh JVM per algorithm)
    jit_csv = RAW_DIR / "jit_cold_vs_warm.csv"
    if jit_csv.exists():
        jit_csv.unlink()
    for alg, n in JIT_CONFIGS:
        run_cmd(
            ["java", *JAVA_FLAGS, "-cp", cp, "ScalingBenchmark", "jit",
             alg, str(n), str(jit_csv)],
            f"Cold-vs-warm JIT ({alg}, n={n})",
        )

    print("\n==> All benchmark suites finished successfully.")


if __name__ == "__main__":
    main()
