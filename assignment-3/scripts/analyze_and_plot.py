"""
Processes benchmark results from parallel_benchmarks.csv:
1. Calculates median, IQR, std dev, speedup S(p), parallel efficiency E(p), vectorization gain.
2. Exports summary tables to data/processed/.
3. Generates 4 figures for the report.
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

# IEEE publication plot styling
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "lines.linewidth": 1.8,
    "lines.markersize": 6,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
})

def process_data():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_csv = RAW_DIR / "parallel_benchmarks.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw benchmark file not found: {raw_csv}. Run run_benchmarks.py first.")

    df = pd.read_csv(raw_csv)
    # Filter out warmups
    df = df[df["is_warmup"] == 0].copy()

    # Summary statistics per (method, matrix_size, thread_count)
    summary_rows = []
    grouped = df.groupby(["method", "matrix_size", "thread_count"])

    for (method, n, p), group in grouped:
        runtimes = group["runtime_sec"].values
        q25, med, q75 = np.percentile(runtimes, [25, 50, 75])
        iqr = q75 - q25
        mean = np.mean(runtimes)
        std = np.std(runtimes, ddof=1) if len(runtimes) > 1 else 0.0
        rss_mb = group["peak_rss_kb"].median() / 1024.0

        summary_rows.append({
            "method": method,
            "matrix_size": n,
            "thread_count": p,
            "median_runtime_sec": med,
            "iqr_sec": iqr,
            "mean_runtime_sec": mean,
            "std_sec": std,
            "peak_rss_mb": rss_mb,
            "reps": len(runtimes)
        })

    df_summary = pd.DataFrame(summary_rows)

    # Compute baseline reference lookup for S(p)
    seq_scalar_map = df_summary[df_summary["method"] == "Sequential_Scalar"].set_index("matrix_size")["median_runtime_sec"].to_dict()

    # Calculate Speedup and Efficiency relative to Sequential Scalar baseline
    speedups = []
    efficiencies = []

    for _, row in df_summary.iterrows():
        n = row["matrix_size"]
        p = row["thread_count"]
        med = row["median_runtime_sec"]
        t_seq = seq_scalar_map.get(n, med)
        s = t_seq / med if med > 0 else 1.0
        e = s / p if p > 0 else 1.0
        speedups.append(s)
        efficiencies.append(e)

    df_summary["speedup_vs_seq_scalar"] = speedups
    df_summary["parallel_efficiency"] = efficiencies

    # Save summary table
    summary_path = PROCESSED_DIR / "parallel_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"[✓] Processed summary saved to {summary_path}")

    return df_summary

def plot_speedup(df_summary):
    plt.figure(figsize=(6.5, 4.2))
    colors = {256: "#9467bd", 512: "#2ca02c", 1024: "#1f77b4", 1536: "#8c564b", 2048: "#ff7f0e", 4096: "#d62728"}
    markers = {256: "^", 512: "s", 1024: "o", 1536: "P", 2048: "D", 4096: "v"}

    threads = sorted(df_summary[df_summary["method"] == "Parallel_Scalar"]["thread_count"].unique())

    # Ideal linear speedup
    plt.plot(threads, threads, "k--", label="Ideal Linear Speedup S(p)=p", alpha=0.6, linewidth=1.5)

    plot_sizes = [512, 1024, 2048, 4096]

    for n in plot_sizes:
        sub_par = df_summary[(df_summary["method"] == "Parallel_Scalar") & (df_summary["matrix_size"] == n)].sort_values("thread_count")
        if not sub_par.empty:
            plt.plot(sub_par["thread_count"], sub_par["speedup_vs_seq_scalar"],
                     marker=markers[n], color=colors[n], label=f"Parallel Scalar n={n}")

        sub_vec = df_summary[(df_summary["method"] == "Parallel_Vectorized") & (df_summary["matrix_size"] == n)].sort_values("thread_count")
        if not sub_vec.empty:
            plt.plot(sub_vec["thread_count"], sub_vec["speedup_vs_seq_scalar"],
                     marker=markers[n], linestyle="--", color=colors[n], label=f"Parallel SIMD n={n}")

    # Mark hardware core zones on Apple M4 (4 P-cores, 6 E-cores, total 10)
    plt.axvline(x=4, color="gray", linestyle=":", alpha=0.7)
    plt.text(4.1, 1.2, "4 P-Cores", fontsize=8, color="#555555", rotation=90)
    plt.axvline(x=10, color="gray", linestyle=":", alpha=0.7)
    plt.text(10.1, 1.2, "10 Physical Cores", fontsize=8, color="#555555", rotation=90)
    plt.axvspan(10, 16, color="lightcoral", alpha=0.15, label="Oversubscription (p > 10)")

    plt.xlabel("Thread Count (p)")
    plt.ylabel("Speedup S(p) = T_seq / T_p")
    plt.title("Strong Scaling Speedup on Apple M4 (10 Cores)")
    plt.xticks(threads)
    plt.grid(True)
    plt.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), framealpha=0.9, fontsize=7.5)
    plt.tight_layout()

    out_file = FIG_DIR / "fig1_strong_scaling_speedup.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"[✓] Generated: {out_file.name}")

def plot_efficiency(df_summary):
    plt.figure(figsize=(6.5, 4.0))
    colors = {256: "#9467bd", 512: "#2ca02c", 1024: "#1f77b4", 1536: "#8c564b", 2048: "#ff7f0e", 4096: "#d62728"}
    markers = {256: "^", 512: "s", 1024: "o", 1536: "P", 2048: "D", 4096: "v"}

    threads = sorted(df_summary[df_summary["method"] == "Parallel_Scalar"]["thread_count"].unique())
    plot_sizes = [512, 1024, 2048, 4096]

    plt.axhline(y=1.0, color="k", linestyle="--", alpha=0.5, label="Ideal Efficiency (E=1.0)")

    for n in plot_sizes:
        sub = df_summary[(df_summary["method"] == "Parallel_Scalar") & (df_summary["matrix_size"] == n)].sort_values("thread_count")
        if not sub.empty:
            plt.plot(sub["thread_count"], sub["parallel_efficiency"],
                     marker=markers[n], color=colors[n], label=f"Scalar n={n}")

    plt.axvline(x=4, color="gray", linestyle=":", alpha=0.7)
    plt.text(4.1, 0.25, "4 P-Cores Boundary", fontsize=8, color="#555555", rotation=90)
    plt.axvline(x=10, color="gray", linestyle=":", alpha=0.7)
    plt.text(10.1, 0.25, "10 Cores (P+E)", fontsize=8, color="#555555", rotation=90)
    plt.axvspan(10, 16, color="lightcoral", alpha=0.15, label="Oversubscription")

    plt.xlabel("Thread Count (p)")
    plt.ylabel("Parallel Efficiency E(p) = S(p) / p")
    plt.title("Parallel Efficiency vs. Thread Count")
    plt.xticks(threads)
    plt.ylim(0, 1.15)
    plt.grid(True)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=8)
    plt.tight_layout()

    out_file = FIG_DIR / "fig2_parallel_efficiency.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"[✓] Generated: {out_file.name}")

def plot_vectorization(df_summary):
    plt.figure(figsize=(6.5, 4.0))

    # Compare Parallel_Scalar vs Parallel_Vectorized strictly
    scalar_df = df_summary[df_summary["method"] == "Parallel_Scalar"].copy()
    vec_df = df_summary[df_summary["method"] == "Parallel_Vectorized"].copy()

    merged = pd.merge(scalar_df, vec_df, on=["matrix_size", "thread_count"], suffixes=("_scalar", "_vector"))
    merged["simd_speedup"] = merged["median_runtime_sec_scalar"] / merged["median_runtime_sec_vector"]

    sizes = sorted(merged["matrix_size"].unique())
    plot_threads = [1, 2, 4, 8, 10]
    bar_width = 0.15
    x = np.arange(len(sizes))

    for idx, p in enumerate(plot_threads):
        sub = merged[merged["thread_count"] == p].sort_values("matrix_size")
        if len(sub) == len(sizes):
            plt.bar(x + (idx - len(plot_threads)/2 + 0.5) * bar_width, sub["simd_speedup"].values,
                    width=bar_width, label=f"p={p} threads")

    plt.axhline(y=2.0, color="r", linestyle="--", alpha=0.6, label="Theoretical NEON Peak (2.0x for f64)")
    plt.axhline(y=1.0, color="k", linestyle=":", alpha=0.5)

    plt.xlabel("Matrix Dimension (n)")
    plt.ylabel("SIMD Speedup Factor (T_scalar / T_simd)")
    plt.title("ARM NEON SIMD Vectorization Speedup across Dimensions")
    plt.xticks(x, [str(s) for s in sizes])
    plt.ylim(0.8, 2.2)
    plt.grid(True, axis="y")
    plt.legend(loc="upper right", framealpha=0.9, fontsize=8)
    plt.tight_layout()

    out_file = FIG_DIR / "fig3_vectorization_impact.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"[✓] Generated: {out_file.name}")

def plot_runtime_scaling(df_summary):
    plt.figure(figsize=(6.5, 4.0))

    methods_to_plot = [
        ("Sequential_Scalar", 1, "#1f77b4", "o-", "Sequential Scalar (p=1)"),
        ("Sequential_Vectorized", 1, "#2ca02c", "s--", "Sequential SIMD (p=1)"),
        ("Parallel_Scalar", 4, "#ff7f0e", "^-", "Parallel Scalar (p=4, P-cores)"),
        ("Parallel_Scalar", 10, "#d62728", "D-", "Parallel Scalar (p=10, all cores)"),
        ("Parallel_Vectorized", 10, "#9467bd", "*-", "Parallel SIMD (p=10, all cores)"),
    ]

    for method, p, color, fmt, label in methods_to_plot:
        sub = df_summary[(df_summary["method"] == method) & (df_summary["thread_count"] == p)].sort_values("matrix_size")
        if not sub.empty:
            plt.plot(sub["matrix_size"], sub["median_runtime_sec"], fmt, color=color, label=label)

    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Matrix Dimension n (log scale)")
    plt.ylabel("Median Execution Time (seconds, log scale)")
    plt.title("Execution Time Scaling across Matrix Sizes")
    plt.xticks([256, 512, 1024, 1536, 2048, 4096], ["256", "512", "1024", "1536", "2048", "4096"])
    plt.grid(True, which="both", linestyle=":")
    plt.legend(loc="upper left", framealpha=0.9, fontsize=8)
    plt.tight_layout()

    out_file = FIG_DIR / "fig4_execution_time_scaling.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"[✓] Generated: {out_file.name}")

def main():
    print("=================================================================")
    print(" Assignment 3 Data Analysis & IEEE Plot Generation")
    print("=================================================================")
    df_summary = process_data()
    plot_speedup(df_summary)
    plot_efficiency(df_summary)
    plot_vectorization(df_summary)
    plot_runtime_scaling(df_summary)
    print("=================================================================")
    print(" [✓] All analysis tables and figures generated successfully!")
    print("=================================================================")

if __name__ == "__main__":
    main()
