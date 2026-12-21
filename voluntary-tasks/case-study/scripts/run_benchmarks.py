#!/usr/bin/env python3
"""
Orchestrates the Case 2 (Real-Time Medical Evaluation Platform) benchmark suite:
  1. Runs verify_medical correctness gate
  2. Records host & compiler metadata (data/raw/environment.json)
  3. Runs window scaling sweep (data/raw/window_scaling.csv)
  4. Runs isolated-process patient scaling & RSS sweep (data/raw/patient_scaling.csv)
  5. Runs Early-Binding rule-change rebuild & out-of-order sweeps
     (data/raw/early_binding_tradeoffs.csv)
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
BENCH_BIN = SRC_DIR / "medical_bench"
VERIFY_BIN = SRC_DIR / "verify_medical"

PATIENT_COUNTS = [100, 500, 1_000, 5_000, 10_000, 25_000]
PATIENT_WINDOW = 900


def run_cmd(cmd: list[str], desc: str) -> None:
    print(f"\n==> {desc}: {' '.join(cmd)}", flush=True)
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
        [str(BENCH_BIN), "window_scaling", str(RAW_DIR / "window_scaling.csv")],
        "Window scaling sweep (Late vs. Early Binding)",
    )

    patient_csv = RAW_DIR / "patient_scaling.csv"
    if patient_csv.exists():
        patient_csv.unlink()
    for P in PATIENT_COUNTS:
        for eng in ["late", "early"]:
            run_cmd(
                [str(BENCH_BIN), "patient_point", eng, str(P), str(PATIENT_WINDOW), str(patient_csv)],
                f"Isolated patient scaling ({eng}, P={P}, W={PATIENT_WINDOW})",
            )

    run_cmd(
        [str(BENCH_BIN), "tradeoffs", str(RAW_DIR / "early_binding_tradeoffs.csv")],
        "Rule-change rebuild & out-of-order sweeps",
    )

    print("\n==> All Case 2 benchmarks finished successfully.")


if __name__ == "__main__":
    main()
