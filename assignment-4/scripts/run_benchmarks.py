"""
Executes the complete multi-node Assignment 4 benchmark suite on the cluster:
  1. Network ping-pong microbenchmark (node0 <-> node1)
  2. Node-0 single-machine baselines (A1 i-j-k, A3 seq i-k-j, A3 pthreads p=2)
  3. Strong scaling across node/worker configurations (Scalar & SIMD, 10 reps + 3 warmups)
  4. Cubic-work weak scaling (2*n^3 / P constant, Scalar & SIMD, 10 reps + 3 warmups)
Supports --resume to skip already completed configurations cleanly.
"""

import argparse
import csv
import os
import signal
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"

STRONG_SIZES = [512, 1024, 1536, 2048, 4096]
# (num_nodes, num_workers, ppr_per_node)
STRONG_CONFIGS = [
    (1, 1, 1),
    (1, 2, 2),
    (2, 2, 1),
    (3, 3, 1),
    (2, 4, 2),
    (3, 6, 2),
]

# Weak scaling: keep 2 * n^3 / P ~= 2.15e9 FLOPs/worker (base n1 = 1024)
# (num_nodes, num_workers, ppr_per_node, matrix_size)
WEAK_CONFIGS = [
    (1, 1, 1, 1024),
    (2, 2, 1, 1288),
    (3, 3, 1, 1480),
    (2, 4, 2, 1624),
    (3, 6, 2, 1864),
]

DEFAULT_REPS = 10
DEFAULT_WARMUPS = 3
DEFAULT_TIMEOUT = 300


def parse_hostfile(hostfile_path: Path):
    hosts = []
    with open(hostfile_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            ip = parts[0]
            slots = 2
            for part in parts[1:]:
                if part.startswith("slots="):
                    slots = int(part.split("=", 1)[1])
            hosts.append((ip, slots))
    if not hosts:
        raise RuntimeError(f"No hosts found in hostfile: {hostfile_path}")
    return hosts


def format_host_arg(hosts, num_nodes):
    selected = hosts[:num_nodes]
    return ",".join(f"{ip}:{slots}" for ip, slots in selected)


def run_with_timeout(cmd, timeout):
    """Run command in its own process group so timeout kills all MPI children cleanly."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)
        return stdout
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.communicate()
        raise


def collect_hardware_info(hosts):
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    info_path = DATA_RAW_DIR / "cluster_hardware_info.txt"
    cmds = [
        ("UNAME", "uname -a"),
        ("LSCPU", "lscpu || sysctl -a | grep -E 'machdep.cpu|hw.memsize'"),
        ("MEMORY", "free -h || vm_stat"),
        ("COMPILER", "gcc --version || cc --version"),
        ("OPENMPI", "mpirun --version"),
        ("HOSTFILE", "\n".join(f"{ip} slots={sl}" for ip, sl in hosts)),
    ]
    with open(info_path, "w") as f:
        for title, cmd in cmds:
            f.write(f"=== {title} ===\n")
            if title == "HOSTFILE":
                f.write(cmd + "\n\n")
                continue
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            f.write(res.stdout + res.stderr + "\n")
    print(f"[✓] Hardware info recorded -> {info_path}")


def run_net_benchmark(hosts, timeout, resume=False):
    out_csv = DATA_RAW_DIR / "network_microbench.csv"
    if resume and out_csv.exists() and out_csv.stat().st_size > 100:
        print(f"[*] Resuming: keeping existing {out_csv.name}")
        return
    if len(hosts) < 2:
        print("[!] Skipping inter-node network ping-pong (requires >= 2 nodes).")
        return
    host_arg = format_host_arg(hosts, 2)
    cmd = ["mpirun", "--host", host_arg, "--map-by", "ppr:1:node", "-np", "2", str(SRC_DIR / "net_bench_mpi")]
    print("[*] Running inter-node network ping-pong microbenchmark (node0 <-> node1)...")
    stdout = run_with_timeout(cmd, timeout)
    with open(out_csv, "w") as f:
        f.write(stdout)
    print(f"[✓] Network microbenchmark saved -> {out_csv}\n")


def run_node0_baselines(sizes, reps, warmups, timeout, resume=False):
    out_csv = DATA_RAW_DIR / "node0_baselines.csv"
    if resume and out_csv.exists() and out_csv.stat().st_size > 500:
        print(f"[*] Resuming: keeping existing {out_csv.name}")
        return
    scalar_bin = str(SRC_DIR / "baselines_node0_scalar")
    simd_bin = str(SRC_DIR / "baselines_node0_simd")

    modes = [
        ("a1_ijk", scalar_bin, 1),
        ("seq_scalar", scalar_bin, 1),
        ("seq_simd", simd_bin, 1),
        ("par_scalar", scalar_bin, 2),
        ("par_simd", simd_bin, 2),
    ]

    skip_ijk_above = None
    with open(out_csv, "w") as f:
        f.write("method,simd_impl,matrix_size,threads,rep_idx,is_warmup,runtime_sec,peak_rss_mb,checksum\n")
        for mode, bin_path, threads in modes:
            for n in sizes:
                if mode == "a1_ijk" and skip_ijk_above is not None and n >= skip_ijk_above:
                    f.write(f"A1_Basic_IJK,None,{n},{threads},0,0,TIMEOUT,0,0\n")
                    print(f"  [SKIP] {mode} N={n} (exceeded budget at smaller size)")
                    continue
                cmd = [bin_path, mode, str(n), str(threads), str(reps), str(warmups)]
                print(f"  [Node0] {mode} (N={n}, threads={threads})...", end=" ", flush=True)
                t0 = time.time()
                try:
                    stdout = run_with_timeout(cmd, timeout)
                    for line in stdout.strip().splitlines():
                        if line.strip():
                            f.write(line + "\n")
                    f.flush()
                    print(f"done ({time.time() - t0:.2f}s)")
                except subprocess.TimeoutExpired:
                    print(f"TIMEOUT (>{timeout}s)")
                    f.write(f"{mode},TIMEOUT,{n},{threads},0,0,TIMEOUT,0,0\n")
                    f.flush()
                    if mode == "a1_ijk":
                        skip_ijk_above = n + 1
    print(f"[✓] Node-0 baselines saved -> {out_csv}\n")


def load_completed_mpi_configs(csv_path, expected_rows):
    completed = set()
    if not csv_path.exists():
        return completed
    counts = {}
    timeouts = set()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["method"], int(row["matrix_size"]), int(row["num_nodes"]), int(row["num_workers"]))
            if row["end_to_end_sec"] == "TIMEOUT":
                timeouts.add(key)
            else:
                counts[key] = counts.get(key, 0) + 1
    for key, cnt in counts.items():
        if cnt >= expected_rows:
            completed.add(key)
    completed |= timeouts
    return completed


def run_mpi_suite(csv_path, configs_list, hosts, reps, warmups, timeout, suite_label, resume=False):
    bins = [
        ("Distributed_MPI_Scalar", SRC_DIR / "dist_mpi_scalar"),
        ("Distributed_MPI_Vectorized", SRC_DIR / "dist_mpi_vector"),
    ]
    header = (
        "method,simd_impl,matrix_size,num_nodes,num_workers,rep_idx,is_warmup,"
        "end_to_end_sec,transfer_max_sec,compute_max_sec,compute_mean_sec,collect_sec,"
        "bytes_transferred_mib,rank0_rss_mb,worker_max_rss_mb,total_cluster_rss_mb,checksum\n"
    )
    expected_rows = reps + warmups
    completed = load_completed_mpi_configs(csv_path, expected_rows) if resume else set()
    file_mode = "a" if (resume and csv_path.exists() and csv_path.stat().st_size > 0) else "w"

    total = len(bins) * len(configs_list)
    step = 0
    with open(csv_path, file_mode) as f:
        if file_mode == "w":
            f.write(header)
        for method_name, bin_path in bins:
            for num_nodes, num_workers, ppr, n in configs_list:
                step += 1
                key = (method_name, n, num_nodes, num_workers)
                if key in completed:
                    print(f"  [{step}/{total}] [RESUME-SKIP] {method_name} (N={n}, M={num_nodes}, P={num_workers})")
                    continue
                if num_nodes > len(hosts):
                    print(f"  [{step}/{total}] [SKIP] {method_name} N={n} M={num_nodes} P={num_workers} (not enough hosts)")
                    continue
                host_arg = format_host_arg(hosts, num_nodes)
                cmd = [
                    "mpirun",
                    "--host", host_arg,
                    "--map-by", f"ppr:{ppr}:node",
                    "-np", str(num_workers),
                    str(bin_path), str(n), str(num_nodes), str(reps), str(warmups)
                ]
                print(f"  [{step}/{total}] [{suite_label}] {method_name} (N={n}, M={num_nodes}, P={num_workers})...", end=" ", flush=True)
                t0 = time.time()
                try:
                    stdout = run_with_timeout(cmd, timeout)
                    for line in stdout.strip().splitlines():
                        if line.strip():
                            f.write(line + "\n")
                    f.flush()
                    print(f"done ({time.time() - t0:.2f}s)")
                except subprocess.TimeoutExpired:
                    print(f"TIMEOUT (>{timeout}s)")
                    f.write(f"{method_name},TIMEOUT,{n},{num_nodes},{num_workers},0,0,TIMEOUT,0,0,0,0,0,0,0,0,0\n")
                    f.flush()
    print(f"[✓] {suite_label} saved -> {csv_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Run Assignment 4 multi-node MPI benchmarks.")
    parser.add_argument("--hostfile", type=str, default=str(BASE_DIR / "hostfile"))
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--quick", action="store_true", help="Run fast smoke benchmark subset.")
    parser.add_argument("--resume", action="store_true", help="Skip already completed configurations.")
    args = parser.parse_args()

    hf_path = Path(args.hostfile)
    if not hf_path.exists():
        alt = BASE_DIR / "infra" / "hostfile"
        if alt.exists():
            hf_path = alt
        else:
            raise FileNotFoundError(f"Hostfile not found at {args.hostfile} or {alt}")

    hosts = parse_hostfile(hf_path)
    collect_hardware_info(hosts)

    if args.quick:
        sizes = [512, 1024]
        strong_list = [(m, p, ppr, n) for n in sizes for (m, p, ppr) in STRONG_CONFIGS if m <= len(hosts)]
        weak_list = [cfg for cfg in WEAK_CONFIGS if cfg[0] <= len(hosts)]
        reps, warmups = 3, 1
    else:
        sizes = STRONG_SIZES
        strong_list = [(m, p, ppr, n) for n in sizes for (m, p, ppr) in STRONG_CONFIGS if m <= len(hosts)]
        weak_list = [cfg for cfg in WEAK_CONFIGS if cfg[0] <= len(hosts)]
        reps, warmups = args.reps, args.warmups

    print("=================================================================")
    print(" Assignment 4 Multi-Node Benchmark Suite")
    print(f" Nodes: {len(hosts)} | Reps: {reps} (+ {warmups} warmups) | Timeout: {args.timeout}s | Resume: {args.resume}")
    print("=================================================================\n")

    run_net_benchmark(hosts, args.timeout, resume=args.resume)
    run_node0_baselines(sizes, reps, warmups, args.timeout, resume=args.resume)
    run_mpi_suite(DATA_RAW_DIR / "strong_scaling.csv", strong_list, hosts, reps, warmups, args.timeout, "StrongScaling", resume=args.resume)
    run_mpi_suite(DATA_RAW_DIR / "weak_scaling.csv", weak_list, hosts, reps, warmups, args.timeout, "WeakScaling", resume=args.resume)
    print("[✓] All multi-node benchmarks finished successfully!")


if __name__ == "__main__":
    main()
