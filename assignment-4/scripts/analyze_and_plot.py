"""
Processes raw Assignment 4 multi-node benchmark CSVs:
  - network_microbench.csv
  - node0_baselines.csv
  - strong_scaling.csv
  - weak_scaling.csv
Computes medians, IQRs, speedups S(P), efficiencies E(P), weak scaling efficiency,
communication breakdown fractions, and cluster memory metrics, and generates 4 IEEE figures.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "report" / "figures"

plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.titlesize": 12,
    "lines.linewidth": 1.8,
    "lines.markersize": 6,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
})


def summarize_baselines(df_base):
    df = df_base[(df_base["is_warmup"] == 0) & (df_base["runtime_sec"] != "TIMEOUT")].copy()
    df["runtime_sec"] = df["runtime_sec"].astype(float)
    df["peak_rss_mb"] = df["peak_rss_mb"].astype(float)

    rows = []
    for (method, simd_impl, n, threads), g in df.groupby(["method", "simd_impl", "matrix_size", "threads"]):
        vals = g["runtime_sec"].values
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        rows.append({
            "method": method,
            "simd_impl": simd_impl,
            "matrix_size": int(n),
            "threads": int(threads),
            "median_sec": med,
            "iqr_sec": q75 - q25,
            "peak_rss_mb": g["peak_rss_mb"].median(),
            "reps": len(vals),
        })
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "baselines_summary.csv", index=False)
    return out


def summarize_mpi(df_raw, df_base_summary, out_name, is_weak=False):
    df = df_raw[(df_raw["is_warmup"] == 0) & (df_raw["end_to_end_sec"] != "TIMEOUT")].copy()
    num_cols = [
        "end_to_end_sec", "transfer_max_sec", "compute_max_sec", "compute_mean_sec",
        "collect_sec", "bytes_transferred_mib", "rank0_rss_mb", "worker_max_rss_mb", "total_cluster_rss_mb"
    ]
    for col in num_cols:
        df[col] = df[col].astype(float)

    seq_scalar_map = df_base_summary[df_base_summary["method"] == "A3_Seq_Scalar"].set_index("matrix_size")["median_sec"].to_dict()
    seq_simd_map = df_base_summary[df_base_summary["method"] == "A3_Seq_SIMD"].set_index("matrix_size")["median_sec"].to_dict()

    rows = []
    for (method, simd_impl, n, m, p), g in df.groupby(["method", "simd_impl", "matrix_size", "num_nodes", "num_workers"]):
        e2e = g["end_to_end_sec"].values
        q25, med_e2e, q75 = np.percentile(e2e, [25, 50, 75])
        med_tr = g["transfer_max_sec"].median()
        med_cmp = g["compute_max_sec"].median()
        med_cmp_mean = g["compute_mean_sec"].median()
        med_col = g["collect_sec"].median()
        comm_total = med_tr + med_col
        comm_frac = comm_total / med_e2e if med_e2e > 0 else 0.0

        t_seq_sc = seq_scalar_map.get(n, np.nan)
        t_seq_sm = seq_simd_map.get(n, np.nan)
        speedup_vs_seq_scalar = t_seq_sc / med_e2e if not np.isnan(t_seq_sc) else np.nan
        eff_vs_seq_scalar = speedup_vs_seq_scalar / p if not np.isnan(speedup_vs_seq_scalar) else np.nan
        own_seq = t_seq_sm if "Vectorized" in method else t_seq_sc
        speedup_own = own_seq / med_e2e if not np.isnan(own_seq) else np.nan
        eff_own = speedup_own / p if not np.isnan(speedup_own) else np.nan

        rows.append({
            "method": method,
            "simd_impl": simd_impl,
            "matrix_size": int(n),
            "num_nodes": int(m),
            "num_workers": int(p),
            "median_e2e_sec": med_e2e,
            "iqr_e2e_sec": q75 - q25,
            "median_transfer_sec": med_tr,
            "median_compute_max_sec": med_cmp,
            "median_compute_mean_sec": med_cmp_mean,
            "median_collect_sec": med_col,
            "comm_fraction": comm_frac,
            "bytes_transferred_mib": g["bytes_transferred_mib"].median(),
            "rank0_rss_mb": g["rank0_rss_mb"].median(),
            "worker_max_rss_mb": g["worker_max_rss_mb"].median(),
            "total_cluster_rss_mb": g["total_cluster_rss_mb"].median(),
            "speedup_vs_seq_scalar": speedup_vs_seq_scalar,
            "efficiency_vs_seq_scalar": eff_vs_seq_scalar,
            "speedup_vs_own_seq": speedup_own,
            "efficiency_vs_own_seq": eff_own,
            "reps": len(e2e),
        })

    out = pd.DataFrame(rows)
    if is_weak and not out.empty:
        weak_effs = []
        for _, row in out.iterrows():
            base = out[(out["method"] == row["method"]) & (out["num_workers"] == 1)]
            t1 = base["median_e2e_sec"].values[0] if not base.empty else row["median_e2e_sec"]
            weak_effs.append(t1 / row["median_e2e_sec"] if row["median_e2e_sec"] > 0 else np.nan)
        out["weak_efficiency"] = weak_effs

    out.to_csv(PROCESSED_DIR / out_name, index=False)
    return out


def plot_strong_scaling(df_strong, df_base):
    plt.figure(figsize=(6.6, 4.2))
    sizes = [1024, 2048, 4096]
    colors = {1024: "#1f77b4", 2048: "#ff7f0e", 4096: "#d62728"}
    markers = {1024: "o", 2048: "D", 4096: "v"}

    workers = sorted(df_strong["num_workers"].unique())
    plt.plot(workers, workers, "k--", alpha=0.55, label="Ideal Linear Speedup S(P)=P")

    for n in sizes:
        sub_sc = df_strong[(df_strong["method"] == "Distributed_MPI_Scalar") & (df_strong["matrix_size"] == n)].sort_values(["num_workers", "num_nodes"])
        # Keep max speedup when same P appears on 1 vs 2 nodes, or plot by config
        sub_sc_agg = sub_sc.groupby("num_workers", as_index=False)["speedup_vs_own_seq"].max()
        if not sub_sc_agg.empty:
            plt.plot(sub_sc_agg["num_workers"], sub_sc_agg["speedup_vs_own_seq"],
                     marker=markers[n], color=colors[n], label=f"MPI Scalar n={n}")

        sub_vec = df_strong[(df_strong["method"] == "Distributed_MPI_Vectorized") & (df_strong["matrix_size"] == n)].sort_values(["num_workers", "num_nodes"])
        sub_vec_agg = sub_vec.groupby("num_workers", as_index=False)["speedup_vs_own_seq"].max()
        if not sub_vec_agg.empty:
            plt.plot(sub_vec_agg["num_workers"], sub_vec_agg["speedup_vs_own_seq"],
                     marker=markers[n], linestyle="--", color=colors[n], label=f"MPI SIMD n={n}")

    # Overlay Node-0 Pthreads p=2 speedup for n=2048
    t_seq_2048 = df_base[(df_base["method"] == "A3_Seq_Scalar") & (df_base["matrix_size"] == 2048)]["median_sec"].values
    t_pth_2048 = df_base[(df_base["method"] == "A3_Pthreads_Scalar") & (df_base["matrix_size"] == 2048)]["median_sec"].values
    if len(t_seq_2048) > 0 and len(t_pth_2048) > 0:
        plt.scatter([2], [t_seq_2048[0] / t_pth_2048[0]], color="black", marker="*", s=110, zorder=5,
                    label="Node-0 Pthreads (p=2, n=2048)")

    plt.xlabel("Distributed MPI Worker Processes (P)")
    plt.ylabel("Speedup S(P) vs. Equivalent Node-0 Sequential")
    plt.title("Multi-Node Strong Scaling Speedup (3 Azure B2s_v2 VMs)")
    plt.xticks(workers)
    plt.grid(True)
    plt.legend(loc="upper left", framealpha=0.9, fontsize=7.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_strong_scaling_speedup.png", dpi=300)
    plt.close()


def plot_phase_breakdown(df_strong):
    plt.figure(figsize=(6.6, 4.2))
    sub = df_strong[(df_strong["method"] == "Distributed_MPI_Vectorized") & (df_strong["matrix_size"] == 2048)].copy()
    if sub.empty:
        sub = df_strong[df_strong["matrix_size"] == df_strong["matrix_size"].max()].copy()
    sub = sub.sort_values(["num_nodes", "num_workers"])

    labels = [f"M={r.num_nodes}, P={r.num_workers}" for _, r in sub.iterrows()]
    x = np.arange(len(labels))
    transfer = sub["median_transfer_sec"].values
    compute = sub["median_compute_max_sec"].values
    collect = sub["median_collect_sec"].values

    plt.bar(x, compute, label="Local Compute (Max Rank)", color="#1f77b4")
    plt.bar(x, transfer, bottom=compute, label="Transfer (Scatter A + Bcast B)", color="#ff7f0e")
    plt.bar(x, collect, bottom=compute + transfer, label="Collect (Gather C)", color="#2ca02c")

    plt.xlabel("Cluster Configuration (M Nodes, P Workers)")
    plt.ylabel("Median Phase Time [seconds]")
    plt.title(f"Computation vs. Network Communication Breakdown (n={int(sub['matrix_size'].iloc[0])}, SIMD)")
    plt.xticks(x, labels, rotation=15)
    plt.grid(True, axis="y")
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_phase_breakdown.png", dpi=300)
    plt.close()


def plot_weak_scaling(df_weak):
    fig, ax1 = plt.subplots(figsize=(6.6, 4.2))
    sub_sc = df_weak[df_weak["method"] == "Distributed_MPI_Scalar"].sort_values("num_workers")
    sub_vc = df_weak[df_weak["method"] == "Distributed_MPI_Vectorized"].sort_values("num_workers")

    labels = [f"P={int(r.num_workers)}\n(M={int(r.num_nodes)}, n={int(r.matrix_size)})" for _, r in sub_vc.iterrows()]
    x = np.arange(len(labels))

    if not sub_sc.empty:
        ax1.plot(x, sub_sc["median_e2e_sec"], "o-", color="#1f77b4", label="MPI Scalar Time [s]")
    if not sub_vc.empty:
        ax1.plot(x, sub_vc["median_e2e_sec"], "s--", color="#d62728", label="MPI SIMD Time [s]")

    ax1.set_xlabel("Constant Cubic Work per Worker (2n^3/P ~= 2.15e9 FLOPs)")
    ax1.set_ylabel("Median End-to-End Runtime [seconds]")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.grid(True)

    ax2 = ax1.twinx()
    if not sub_vc.empty and "weak_efficiency" in sub_vc:
        ax2.plot(x, sub_vc["weak_efficiency"], "^:", color="#2ca02c", label="Weak Efficiency (SIMD)")
        ax2.set_ylabel("Weak Scaling Efficiency E_weak(P)")
        ax2.set_ylim(0, 1.15)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.9, fontsize=8)
    plt.title("Cubic-Work Weak Scaling Across Multi-Node Cluster")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_weak_scaling.png", dpi=300)
    plt.close()


def plot_baselines_and_memory(df_strong, df_base):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Cross-Assignment Runtime Progression on Node 0 / Cluster
    series = [
        ("A1_Basic_IJK", df_base[df_base["method"] == "A1_Basic_IJK"], "o:", "#7f7f7f", "A1 Basic i-j-k (Seq)"),
        ("A3_Seq_Scalar", df_base[df_base["method"] == "A3_Seq_Scalar"], "s-", "#1f77b4", "A3 Optimized i-k-j (Seq)"),
        ("A3_Pthreads_SIMD", df_base[df_base["method"] == "A3_Pthreads_SIMD"], "^--", "#ff7f0e", "A3 Pthreads+SIMD (Node 0, p=2)"),
        ("MPI_SIMD_3Nodes", df_strong[(df_strong["method"] == "Distributed_MPI_Vectorized") & (df_strong["num_workers"] == df_strong["num_workers"].max())], "D-", "#d62728", "A4 Distributed MPI+SIMD (Max P)"),
    ]
    for _, sub, fmt, col, lbl in series:
        if not sub.empty:
            s = sub.sort_values("matrix_size")
            ycol = "median_e2e_sec" if "median_e2e_sec" in s.columns else "median_sec"
            ax1.plot(s["matrix_size"], s[ycol], fmt, color=col, label=lbl)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Matrix Dimension n")
    ax1.set_ylabel("Median Runtime [s, log scale]")
    ax1.set_title("(a) Execution Time Across Assignments 1-4")
    ax1.grid(True, which="both")
    ax1.legend(loc="upper left", fontsize=7.5)

    # Panel B: Per-Worker vs Cluster Aggregate Memory at n=4096 (or max N)
    max_n = df_strong["matrix_size"].max()
    mem_sub = df_strong[(df_strong["method"] == "Distributed_MPI_Vectorized") & (df_strong["matrix_size"] == max_n)].sort_values("num_workers")
    if not mem_sub.empty:
        x = np.arange(len(mem_sub))
        lbls = [f"M={int(r.num_nodes)}\nP={int(r.num_workers)}" for _, r in mem_sub.iterrows()]
        ax2.plot(x, mem_sub["rank0_rss_mb"], "o-", color="#1f77b4", label="Rank 0 Peak RSS [MiB]")
        ax2.plot(x, mem_sub["worker_max_rss_mb"], "s--", color="#2ca02c", label="Max Worker RSS [MiB]")
        ax2.plot(x, mem_sub["total_cluster_rss_mb"], "D-", color="#d62728", label="Cluster Aggregate RSS [MiB]")
        ax2.set_xticks(x)
        ax2.set_xticklabels(lbls, fontsize=8)
    ax2.set_xlabel("Cluster Configuration")
    ax2.set_ylabel("Peak Resident Memory [MiB]")
    ax2.set_title(f"(b) Per-Rank vs. Cluster Aggregate RSS (n={max_n})")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_baselines_and_memory.png", dpi=300)
    plt.close()


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_csv(RAW_DIR / "node0_baselines.csv")
    df_strong_raw = pd.read_csv(RAW_DIR / "strong_scaling.csv")
    df_weak_raw = pd.read_csv(RAW_DIR / "weak_scaling.csv")

    df_base_sum = summarize_baselines(df_base)
    df_strong_sum = summarize_mpi(df_strong_raw, df_base_sum, "strong_summary.csv", is_weak=False)
    df_weak_sum = summarize_mpi(df_weak_raw, df_base_sum, "weak_summary.csv", is_weak=True)

    plot_strong_scaling(df_strong_sum, df_base_sum)
    plot_phase_breakdown(df_strong_sum)
    plot_weak_scaling(df_weak_sum)
    plot_baselines_and_memory(df_strong_sum, df_base_sum)
    print("[✓] Assignment 4 analysis and IEEE figures generated successfully!")


if __name__ == "__main__":
    main()
