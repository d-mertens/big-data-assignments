#!/usr/bin/env python3
"""
Processes raw CSV outputs from ScalingBenchmark and produces:
  - data/processed/scaling_summary.csv
  - data/processed/nmax_comparison.csv
  - data/processed/case_summary.csv
  - data/processed/jit_summary.csv
  - data/processed/opcounts_summary.csv
  - report/figures/fig1_scaling_and_budgets.png
  - report/figures/fig2_normalized_cache_and_jit.png
  - report/figures/fig3_best_avg_worst_cases.png
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "report" / "figures"

# Colorblind-safe palette (Okabe-Ito inspired)
ALG_META = {
    "radix": {
        "label": r"LSD Radix Sort — $O(n)$",
        "short": "Radix Sort",
        "color": "#0072B2",
        "marker": "o",
        "baseline_n": 65_536,
    },
    "merge": {
        "label": r"Merge Sort — $O(n \log n)$",
        "short": "Merge Sort",
        "color": "#E69F00",
        "marker": "s",
        "baseline_n": 65_536,
    },
    "insertion": {
        "label": r"Insertion Sort — $O(n^2)$",
        "short": "Insertion Sort",
        "color": "#D55E00",
        "marker": "^",
        "baseline_n": 8_192,
    },
}

DIST_COLORS = {
    "sorted": "#009E73",
    "random": "#0072B2",
    "reversed": "#D55E00",
}

DIST_LABELS = {
    "sorted": "Sorted (Best)",
    "random": "Random (Avg)",
    "reversed": "Reversed (Worst)",
}

# Apple M4 P-core cache capacities (2 int arrays: working array + aux/template)
L1D_BYTES = 131_072      # 128 KiB
L2_BYTES = 16_777_216    # 16 MiB
BYTES_PER_INT_PAIR = 8   # a[n] + aux[n] = 8 bytes/element
L1D_MAX_N = L1D_BYTES // BYTES_PER_INT_PAIR  # 16,384
L2_MAX_N = L2_BYTES // BYTES_PER_INT_PAIR    # 2,097,152

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def f_theory(alg: str, n: float) -> float:
    if alg == "radix":
        return float(n)
    if alg == "merge":
        return float(n) * math.log2(max(float(n), 2.0))
    if alg == "insertion":
        return float(n) * float(n)
    raise ValueError(alg)


def invert_f_theory(alg: str, target: float) -> float:
    """Solve f_theory(alg, n) = target for n >= 2."""
    if alg == "radix":
        return target
    if alg == "insertion":
        return math.sqrt(max(target, 0.0))
    if alg == "merge":
        lo, hi = 2.0, max(target, 4.0)
        while hi * math.log2(hi) < target:
            hi *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if mid * math.log2(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    raise ValueError(alg)


def fmt_si(val: float, _pos: int | None = None) -> str:
    if val >= 1e9:
        return f"{val/1e9:g}B"
    if val >= 1e6:
        return f"{val/1e6:g}M"
    if val >= 1e3:
        return f"{val/1e3:g}k"
    return f"{val:g}"


def fmt_n_compact(n: float) -> str:
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    if n >= 1e3:
        return f"{n/1e3:.1f}k"
    return f"{n:.0f}"


def compute_scaling_and_nmax(sweep_df: pd.DataFrame, nmax_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sweep = sweep_df.sort_values(["algorithm", "n"]).copy()
    sweep["f_n"] = [f_theory(a, n) for a, n in zip(sweep["algorithm"], sweep["n"])]
    sweep["time_over_fn"] = sweep["median_sec"] / sweep["f_n"]

    # Normalize relative to each algorithm's L2-resident baseline
    norm_vals = []
    for _, row in sweep.iterrows():
        alg = row["algorithm"]
        b_n = ALG_META[alg]["baseline_n"]
        base_rows = sweep[(sweep["algorithm"] == alg) & (sweep["n"] == b_n)]
        if base_rows.empty:
            alg_rows = sweep[sweep["algorithm"] == alg]
            idx = (alg_rows["n"] - b_n).abs().idxmin()
            base_rate = sweep.loc[idx, "time_over_fn"]
        else:
            base_rate = base_rows["time_over_fn"].iloc[0]
        norm_vals.append(row["time_over_fn"] / base_rate)
    sweep["norm_time_per_op"] = norm_vals

    # Compute empirical log-log slope over large-n regime (sweep points >= baseline_n)
    fit_rows = {}
    for alg, g in sweep.groupby("algorithm"):
        sub = g[(g["phase"] == "sweep") & (g["n"] >= ALG_META[alg]["baseline_n"])]
        if len(sub) >= 3:
            log_n = np.log(sub["n"].to_numpy(dtype=float))
            log_t = np.log(sub["median_sec"].to_numpy(dtype=float))
            slope, _intercept = np.polyfit(log_n, log_t, 1)
            r2 = float(np.corrcoef(log_n, log_t)[0, 1] ** 2)
            fit_rows[alg] = (float(slope), r2)
        else:
            fit_rows[alg] = (np.nan, np.nan)

    sweep["emp_slope_large_n"] = sweep["algorithm"].map(lambda a: fit_rows[a][0])
    sweep["emp_r2_large_n"] = sweep["algorithm"].map(lambda a: fit_rows[a][1])

    # Build n_max comparison table (L2 extrapolation + multi-budget growth ratios)
    comp_rows = []
    for alg in ["radix", "merge", "insertion"]:
        b_n = ALG_META[alg]["baseline_n"]
        base_rows = sweep[(sweep["algorithm"] == alg) & (sweep["n"] == b_n)]
        if base_rows.empty:
            alg_rows = sweep[sweep["algorithm"] == alg]
            idx = (alg_rows["n"] - b_n).abs().idxmin()
            b_n_actual = int(sweep.loc[idx, "n"])
            b_time = float(sweep.loc[idx, "median_sec"])
        else:
            b_n_actual = b_n
            b_time = float(base_rows["median_sec"].iloc[0])
        c_l2 = b_time / f_theory(alg, b_n_actual)

        alg_nmax = nmax_df[nmax_df["algorithm"] == alg].sort_values("budget_sec").reset_index(drop=True)
        slope, r2 = fit_rows[alg]

        for i, row in alg_nmax.iterrows():
            budget = float(row["budget_sec"])
            n_obs = int(row["n_max"])
            n_pred = invert_f_theory(alg, budget / c_l2)
            obs_over_pred = n_obs / n_pred if n_pred > 0 else np.nan

            # Growth ratio vs previous budget
            if i == 0:
                obs_ratio = np.nan
                theo_ratio = np.nan
                budget_mult = np.nan
            else:
                prev = alg_nmax.iloc[i - 1]
                prev_b = float(prev["budget_sec"])
                prev_n = int(prev["n_max"])
                budget_mult = budget / prev_b
                obs_ratio = n_obs / prev_n if prev_n > 0 else np.nan
                theo_next_from_prev = invert_f_theory(alg, budget_mult * f_theory(alg, prev_n))
                theo_ratio = theo_next_from_prev / prev_n if prev_n > 0 else np.nan

            comp_rows.append({
                "algorithm": alg,
                "budget_sec": budget,
                "n_max_obs": n_obs,
                "median_sec": float(row["median_sec"]),
                "iqr_sec": float(row["iqr_sec"]),
                "bracket_lo": int(row["bracket_lo"]),
                "bracket_hi": int(row["bracket_hi"]),
                "capped": int(row["capped"]),
                "gc_count_total": int(row["gc_count_total"]),
                "heap_used_mb": float(row["heap_used_mb"]),
                "baseline_n": b_n_actual,
                "baseline_sec": b_time,
                "n_max_pred_l2": n_pred,
                "obs_over_pred_l2": obs_over_pred,
                "budget_mult": budget_mult,
                "obs_growth_ratio": obs_ratio,
                "theo_growth_ratio": theo_ratio,
                "emp_slope_large_n": slope,
                "emp_r2_large_n": r2,
            })

    comp_df = pd.DataFrame(comp_rows)
    return sweep, comp_df


def summarize_jit(jit_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for alg, g in jit_df.groupby("algorithm"):
        g = g.sort_values("invocation")
        steady = g[g["invocation"] >= 20]["runtime_ms"].median()
        first = g[g["invocation"] == 1]["runtime_ms"].iloc[0]
        p5 = g[g["invocation"] == 5]["runtime_ms"].iloc[0]
        total_gc = int(g["gc_count_delta"].sum())
        total_gc_ms = int(g["gc_time_ms_delta"].sum())
        rows.append({
            "algorithm": alg,
            "n": int(g["n"].iloc[0]),
            "inv1_ms": first,
            "inv5_ms": p5,
            "steady_median_ms": steady,
            "cold_over_warm_ratio": first / steady if steady > 0 else np.nan,
            "total_gc_count": total_gc,
            "total_gc_time_ms": total_gc_ms,
        })
    return pd.DataFrame(rows)


def summarize_opcounts(ops_df: pd.DataFrame) -> pd.DataFrame:
    df = ops_df.copy()
    df["cmp_per_n"] = df["comparisons"] / df["n"]
    df["cmp_per_nlogn"] = df["comparisons"] / (df["n"] * np.log2(df["n"]))
    df["cmp_per_n2"] = df["comparisons"] / (df["n"].astype(float) ** 2)
    df["writes_per_n"] = df["array_writes"] / df["n"]
    return df


def plot_fig1_scaling(sweep: pd.DataFrame, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.5))

    # Vertical cache-capacity markers (for 2 int[] arrays: working + aux)
    ax.axvline(L1D_MAX_N, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axvline(L2_MAX_N, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(L1D_MAX_N * 1.10, 1.35e-4, "P-core L1d\n(128 KiB ≈ 16k ints)",
            fontsize=7.2, color="#555555", va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.text(L2_MAX_N * 1.10, 1.35e-4, "P-core L2\n(16 MiB ≈ 2.1M ints)",
            fontsize=7.2, color="#555555", va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    # Horizontal time budget lines
    for b, lbl in [(0.1, "0.1 s"), (1.0, "1.0 s"), (5.0, "5.0 s")]:
        ax.axhline(b, color="#888888", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.text(1.15e3, b * 1.12, f"Budget: {lbl}", fontsize=7.6, color="#555555")

    # Plot power-of-two sweep curves only (avoids zig-zag with binary-search points)
    for alg in ["radix", "merge", "insertion"]:
        m = ALG_META[alg]
        g = sweep[(sweep["algorithm"] == alg) & (sweep["phase"] == "sweep")].sort_values("n")
        ax.errorbar(
            g["n"], g["median_sec"],
            yerr=g["iqr_sec"] / 2.0,
            color=m["color"], marker=m["marker"], markersize=4.5,
            linewidth=1.7, capsize=2, elinewidth=0.9,
            label=m["label"], zorder=3,
        )

    # Highlight n_max points with clean offset labels
    offsets = {
        ("radix", 0.1): (6, -15),
        ("radix", 1.0): (-8, -16),
        ("radix", 5.0): (-44, 12),
        ("merge", 0.1): (2, -16),
        ("merge", 1.0): (18, -15),
        ("merge", 5.0): (-2, 11),
        ("insertion", 0.1): (18, -13),
        ("insertion", 1.0): (20, -13),
        ("insertion", 5.0): (28, -2),
    }
    for _, row in comp.iterrows():
        alg = row["algorithm"]
        b = float(row["budget_sec"])
        n_max = int(row["n_max_obs"])
        t = float(row["median_sec"])
        is_capped = int(row["capped"]) == 1
        m = ALG_META[alg]
        ax.scatter([n_max], [t], s=78, facecolors="white", edgecolors=m["color"], linewidths=2.0, zorder=5)
        dx, dy = offsets.get((alg, b), (0, 10))
        lbl = f"{fmt_n_compact(n_max)}* (mem cap)" if is_capped else fmt_n_compact(n_max)
        ax.annotate(
            lbl,
            xy=(n_max, t), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold", color=m["color"], ha="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input size $n$ (32-bit signed integers)")
    ax.set_ylabel("Median execution time (s)")
    ax.set_title("Empirical Scaling Curves and Maximum Feasible $n_{\\max}$ Across Time Budgets (Random Input)")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax.set_ylim(1.0e-4, 24)
    ax.set_xlim(800, 6.5e8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_scaling_and_budgets.png", dpi=300)
    plt.close(fig)


def plot_fig2_cache_and_jit(sweep: pd.DataFrame, jit_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.65))

    # Panel (a): Normalized time per theoretical work unit vs n (steady-state n >= 16k)
    ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.axvline(L1D_MAX_N, color="#777777", linestyle=":", linewidth=1.0)
    ax1.axvline(L2_MAX_N, color="#777777", linestyle=":", linewidth=1.0)
    ax1.text(L1D_MAX_N * 1.12, 1.66, "L1d\n(16k)", fontsize=7.2, color="#555555", va="top")
    ax1.text(L2_MAX_N * 1.12, 1.66, "L2\n(2.1M)", fontsize=7.2, color="#555555", va="top")

    for alg in ["radix", "merge", "insertion"]:
        m = ALG_META[alg]
        g = sweep[(sweep["algorithm"] == alg) & (sweep["phase"] == "sweep") & (sweep["n"] >= 16384)].sort_values("n")
        ax1.plot(
            g["n"], g["norm_time_per_op"],
            color=m["color"], marker=m["marker"], markersize=4, linewidth=1.6,
            label=f"{m['short']} ($2^k$)",
        )

    # Show non-power-of-two binary-search points for Radix Sort to reveal cache-set aliasing
    radix_bs = sweep[(sweep["algorithm"] == "radix") & (sweep["phase"] != "sweep")].sort_values("n")
    if not radix_bs.empty:
        ax1.scatter(
            radix_bs["n"], radix_bs["norm_time_per_op"],
            s=28, facecolors="white", edgecolors=ALG_META["radix"]["color"],
            linewidths=1.2, zorder=4, label="Radix (non-$2^k$)",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(12_000, 6.2e8)
    ax1.set_ylim(0.72, 1.72)
    ax1.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax1.set_xlabel("Input size $n$ (C2-warmed, $n \\geq 16$k)")
    ax1.set_ylabel("Normalized $T(n)/f(n)$ (L2 baseline = 1.0)")
    ax1.set_title("(a) Memory-Hierarchy Cost per Op")
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)

    # Panel (b): Cold-vs-Warm JIT (fresh JVM invocation time / steady-state median)
    ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8)
    for alg in ["radix", "merge", "insertion"]:
        m = ALG_META[alg]
        g = jit_df[jit_df["algorithm"] == alg].sort_values("invocation")
        steady = g[g["invocation"] >= 20]["runtime_ms"].median()
        n_val = int(g["n"].iloc[0])
        ax2.plot(
            g["invocation"], g["runtime_ms"] / steady,
            color=m["color"], marker=m["marker"], markersize=3.2, linewidth=1.4,
            label=f"{m['short']} ($n$={fmt_si(n_val)})",
        )

    ax2.set_xlabel("Invocation # in fresh JVM (no prior warm-up)")
    ax2.set_ylabel("Relative runtime (steady-state = 1.0)")
    ax2.set_title("(b) HotSpot JIT Warm-Up Overhead")
    ax2.set_xlim(0.5, 30.5)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_normalized_cache_and_jit.png", dpi=300)
    plt.close(fig)


def plot_fig3_cases(case_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    algs = ["radix", "merge", "insertion"]
    dists = ["sorted", "random", "reversed"]
    x = np.arange(len(algs))
    width = 0.25

    # Panel (a): Fixed n = 100,000 runtime across distributions
    fixed_100k = case_df[(case_df["mode"] == "fixed") & (case_df["n"] == 100_000)]
    for i, dist in enumerate(dists):
        vals = []
        for alg in algs:
            row = fixed_100k[(fixed_100k["algorithm"] == alg) & (fixed_100k["distribution"] == dist)]
            vals.append(float(row["median_sec"].iloc[0]) * 1000.0 if not row.empty else np.nan)
        bars = ax1.bar(x + (i - 1) * width, vals, width, color=DIST_COLORS[dist], label=DIST_LABELS[dist])
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                if v < 0.1:
                    lbl = f"{v:.2f}"
                elif v < 100:
                    lbl = f"{v:.1f}"
                else:
                    lbl = f"{v:.0f}"
                ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.15, lbl,
                         ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ALG_META[a]["short"] for a in algs])
    ax1.set_ylabel("Median runtime at $n = 100\\text{k}$ (ms)")
    ax1.set_title("(a) Input Sensitivity at Fixed $n = 100\\text{k}$")
    ax1.set_ylim(0.015, max(float(fixed_100k["median_sec"].max()) * 1000.0 * 4.5, 5000))
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)

    # Panel (b): n_max at 0.1 s budget across distributions
    nmax_01 = case_df[case_df["mode"].isin(["nmax_0.1s", "nmax_0.1s_capped"])]
    for i, dist in enumerate(dists):
        vals = []
        capped_flags = []
        for alg in algs:
            row = nmax_01[(nmax_01["algorithm"] == alg) & (nmax_01["distribution"] == dist)]
            if not row.empty:
                vals.append(float(row["n"].iloc[0]))
                capped_flags.append(row["mode"].iloc[0].endswith("capped"))
            else:
                vals.append(np.nan)
                capped_flags.append(False)
        bars = ax2.bar(x + (i - 1) * width, vals, width, color=DIST_COLORS[dist], label=DIST_LABELS[dist])
        for bar, v, is_cap in zip(bars, vals, capped_flags):
            if np.isfinite(v):
                lbl = fmt_n_compact(v) + ("*" if is_cap else "")
                ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.18, lbl,
                         ha="center", va="bottom", fontsize=6.4, rotation=0)

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([ALG_META[a]["short"] for a in algs])
    ax2.yaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax2.set_ylabel("Maximum feasible $n_{\\max}$ (0.1 s budget)")
    ax2.set_title("(b) Feasible $n_{\\max}$ Under 0.1 s Budget")
    ax2.set_ylim(5e3, 4e8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_best_avg_worst_cases.png", dpi=300)
    plt.close(fig)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sweep_df = pd.read_csv(RAW_DIR / "scaling_sweep.csv")
    nmax_df = pd.read_csv(RAW_DIR / "nmax_results.csv")
    case_df = pd.read_csv(RAW_DIR / "case_sensitivity.csv")
    jit_df = pd.read_csv(RAW_DIR / "jit_cold_vs_warm.csv")
    ops_df = pd.read_csv(RAW_DIR / "op_counts.csv")

    sweep_sum, nmax_comp = compute_scaling_and_nmax(sweep_df, nmax_df)
    jit_sum = summarize_jit(jit_df)
    ops_sum = summarize_opcounts(ops_df)

    sweep_sum.to_csv(PROC_DIR / "scaling_summary.csv", index=False)
    nmax_comp.to_csv(PROC_DIR / "nmax_comparison.csv", index=False)
    case_df.to_csv(PROC_DIR / "case_summary.csv", index=False)
    jit_sum.to_csv(PROC_DIR / "jit_summary.csv", index=False)
    ops_sum.to_csv(PROC_DIR / "opcounts_summary.csv", index=False)

    plot_fig1_scaling(sweep_sum, nmax_comp)
    plot_fig2_cache_and_jit(sweep_sum, jit_df)
    plot_fig3_cases(case_df)

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    print("\n=== n_max Comparison (L2 Extrapolation & Budget Growth Ratios) ===")
    print(nmax_comp[[
        "algorithm", "budget_sec", "n_max_obs", "median_sec", "iqr_sec",
        "n_max_pred_l2", "obs_over_pred_l2", "obs_growth_ratio", "theo_growth_ratio",
        "emp_slope_large_n", "emp_r2_large_n", "gc_count_total", "heap_used_mb", "capped"
    ]].to_string(index=False))

    print("\n=== Cold-vs-Warm JIT Summary ===")
    print(jit_sum.to_string(index=False))

    print("\n=== Case Sensitivity: n_max at 0.1 s ===")
    print(case_df[case_df["mode"].str.startswith("nmax")][
        ["algorithm", "distribution", "mode", "n", "median_sec", "gc_count_total", "heap_used_mb"]
    ].to_string(index=False))

    print("\n=== Case Sensitivity: Fixed n = 100,000 ===")
    print(case_df[(case_df["mode"] == "fixed") & (case_df["n"] == 100_000)][
        ["algorithm", "distribution", "n", "median_sec", "iqr_sec"]
    ].to_string(index=False))

    print("\n=== Operation Counts at n = 32,000 ===")
    print(ops_sum[ops_sum["n"] == 32_000][
        ["algorithm", "distribution", "n", "comparisons", "array_writes", "loop_iterations", "writes_per_n"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
