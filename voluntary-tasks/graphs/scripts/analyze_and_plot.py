#!/usr/bin/env python3
"""
Processes raw CSV outputs from graph_bench and generates:
  - data/processed/scaling_summary.csv
  - data/processed/storage_summary.csv
  - data/processed/cycles_summary.csv
  - report/figures/fig1_sparse_vs_dense_scaling.png
  - report/figures/fig2_storage_memory_and_speed.png
  - report/figures/fig3_cycle_detection.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "report" / "figures"

# Colorblind-safe palette (Okabe-Ito)
COL_KAHN = "#0072B2"
COL_DFS = "#D55E00"
COL_CSR = "#0072B2"
COL_ADJ = "#E69F00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 9.2,
    "axes.labelsize": 10.2,
    "axes.titlesize": 10.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fmt_si(val: float, _pos: int | None = None) -> str:
    if val >= 1e6:
        return f"{val/1e6:g}M"
    if val >= 1e3:
        return f"{val/1e3:g}k"
    return f"{val:g}"


def fit_loglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lx = np.log(x.astype(float))
    ly = np.log(y.astype(float))
    slope, _intercept = np.polyfit(lx, ly, 1)
    r2 = float(np.corrcoef(lx, ly)[0, 1] ** 2)
    return float(slope), r2


def summarize_scaling(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["ns_per_ve"] = (df["median_sec"] * 1e9) / (df["V"] + df["E"])
    df["struct_mb"] = df["struct_bytes"] / (1024.0 ** 2)

    fit_rows = []
    for (regime, param, alg), g in df.groupby(["regime", "param", "algorithm"]):
        g = g.sort_values("V")
        # Fit slope over the larger-V points to reduce small-overhead bias
        min_v = 10_000 if regime == "sparse" else 500
        sub = g[g["V"] >= min_v]
        if len(sub) < 3:
            sub = g
        b_v, r2_v = fit_loglog(sub["V"].to_numpy(), sub["median_sec"].to_numpy())
        b_ve, r2_ve = fit_loglog((sub["V"] + sub["E"]).to_numpy(), sub["median_sec"].to_numpy())
        max_row = g.iloc[-1]
        fit_rows.append({
            "regime": regime,
            "param": param,
            "algorithm": alg,
            "slope_vs_V": b_v,
            "r2_vs_V": r2_v,
            "slope_vs_VE": b_ve,
            "r2_vs_VE": r2_ve,
            "max_V": int(max_row["V"]),
            "max_E": int(max_row["E"]),
            "max_med_ms": float(max_row["median_sec"]) * 1000.0,
            "max_struct_mb": float(max_row["struct_mb"]),
            "max_ns_per_ve": float(max_row["ns_per_ve"]),
            "max_levels": int(max_row["num_levels"]),
        })
    return df, pd.DataFrame(fit_rows)


def summarize_storage(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["struct_mb"] = df["struct_bytes"] / (1024.0 ** 2)
    df["ns_per_ve"] = (df["median_sec"] * 1e9) / (df["V"] + df["E"])

    csr = df[df["representation"] == "csr"].copy()
    adj = df[df["representation"] == "adjlist"].copy()
    merged = csr.merge(
        adj,
        on=["regime", "param", "V", "algorithm"],
        suffixes=("_csr", "_adj"),
    )
    merged["struct_ratio_adj_over_csr"] = merged["struct_bytes_adj"] / merged["struct_bytes_csr"]
    merged["rss_ratio_adj_over_csr"] = merged["peak_rss_mb_adj"] / merged["peak_rss_mb_csr"]
    merged["time_ratio_adj_over_csr"] = merged["median_sec_adj"] / merged["median_sec_csr"]
    return merged


def summarize_cycles(df: pd.DataFrame) -> pd.DataFrame:
    def iqr(s: pd.Series) -> float:
        return float(np.percentile(s, 75) - np.percentile(s, 25))

    df = df.copy()
    df["runtime_ms"] = df["runtime_sec"] * 1000.0
    df["frac_processed"] = df["processed"] / df["V"]
    df["frac_edges"] = df["edges_scanned"] / df["E"]

    summary = df.groupby(["experiment", "placement", "k_cycles", "algorithm"]).agg(
        trials=("runtime_ms", "count"),
        detection_rate=("has_cycle", "mean"),
        median_ms=("runtime_ms", "median"),
        iqr_ms=("runtime_ms", iqr),
        median_frac_proc=("frac_processed", "median"),
        median_frac_edges=("frac_edges", "median"),
        median_witness_len=("witness_len", "median"),
    ).reset_index()

    # Add DFS speedup vs Kahn for each (experiment, placement, k_cycles)
    kahn_med = summary[summary["algorithm"] == "kahn"].set_index(["experiment", "placement", "k_cycles"])["median_ms"]
    summary["speedup_vs_kahn"] = summary.apply(
        lambda r: kahn_med.get((r["experiment"], r["placement"], r["k_cycles"]), np.nan) / r["median_ms"],
        axis=1,
    )
    return summary


def plot_fig0_etl_dag() -> None:
    """Draws the 8-task ETL DAG across Kahn's 5 parallel stages plus the injected T7->T2 cycle."""
    fig, ax = plt.subplots(figsize=(8.2, 2.85))
    ax.set_xlim(-0.94, 8.94)
    ax.set_ylim(-0.95, 2.36)
    ax.axis("off")

    # Stage bands (left to right)
    stage_xs = [0.0, 2.0, 4.0, 6.0, 8.0]
    for i, sx in enumerate(stage_xs):
        rect = FancyBboxPatch(
            (sx - 0.78, -0.18), 1.56, 2.15,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#f4f6f8" if i % 2 == 0 else "#edf1f5",
            edgecolor="#d5dce3", linewidth=0.8, zorder=0,
        )
        ax.add_patch(rect)
        ax.text(sx, 2.14, f"Stage {i + 1}", ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#334155")

    # Node definitions: (id, label, x, y, blocked_by_cycle)
    nodes = {
        0: ("T0\nIngest", 0.0, 0.90, False),
        1: ("T1\nCleanLogs", 2.0, 1.48, False),
        2: ("T2\nParseEvents", 2.0, 0.32, True),
        3: ("T3\nJoinUsers", 4.0, 1.48, True),
        4: ("T4\nAggregate", 4.0, 0.32, True),
        5: ("T5\nTrainModel", 6.0, 1.48, True),
        6: ("T6\nBuildReport", 6.0, 0.32, True),
        7: ("T7\nPublish", 8.0, 0.90, True),
    }

    bw, bh = 1.24, 0.56
    dag_edges = [
        (0, 1), (0, 2),
        (1, 3), (2, 3), (2, 4),
        (3, 5), (4, 5), (4, 6),
        (5, 7), (6, 7),
    ]

    # Witness cycle edges highlighted subtly in DFS witness T3->T5->T7->T2->T3
    witness_edges = {(3, 5), (5, 7), (2, 3)}

    # Draw DAG edges first
    for u, v in dag_edges:
        _, x1, y1, _ = nodes[u]
        _, x2, y2, _ = nodes[v]
        start = (x1 + bw / 2.0, y1)
        end = (x2 - bw / 2.0, y2)
        if u == 0:
            start = (x1 + bw / 2.0, y1 + (0.09 if v == 1 else -0.09))
        if v == 7:
            end = (x2 - bw / 2.0, y2 + (0.09 if u == 5 else -0.09))

        is_wit = (u, v) in witness_edges
        arrow = FancyArrowPatch(
            start, end,
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color="#334155" if not is_wit else "#9a3412",
            linewidth=1.3 if not is_wit else 1.75,
            shrinkA=1.5, shrinkB=2.0,
            zorder=2,
        )
        ax.add_patch(arrow)

    # Draw injected cycle back-edge T7 -> T2 routed cleanly beneath the stage bands
    _, x7, y7, _ = nodes[7]
    _, x2, y2, _ = nodes[2]
    cyc_arrow = FancyArrowPatch(
        (x7, y7 - bh / 2.0), (x2, y2 - bh / 2.0),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color="#c0392b", linestyle="--", linewidth=1.8,
        shrinkA=2.0, shrinkB=2.5,
        zorder=3,
    )
    ax.add_patch(cyc_arrow)
    ax.text(
        5.0, -0.58,
        "Injected edge: T7_Publish \u2192 T2_ParseEvents  (creates DFS witness T3 \u2192 T5 \u2192 T7 \u2192 T2 \u2192 T3)",
        ha="center", va="center", fontsize=7.6, color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#f3c6c2", lw=0.7),
    )

    # Draw task boxes
    for nid, (lbl, nx, ny, blocked) in nodes.items():
        fc = "#fff5eb" if blocked else "#e8f5ee"
        ec = "#c2410c" if blocked else "#0f766e"
        box = FancyBboxPatch(
            (nx - bw / 2.0, ny - bh / 2.0), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=4,
        )
        ax.add_patch(box)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=7.6,
                color="#1e293b", linespacing=1.18, zorder=5)

    # Legend along the bottom
    handles = [
        Patch(facecolor="#e8f5ee", edgecolor="#0f766e", linewidth=1.2, label="Unblocked by T7\u2192T2 (Kahn outputs T0, T1)"),
        Patch(facecolor="#fff5eb", edgecolor="#c2410c", linewidth=1.2, label="Blocked by cycle (Kahn leaves T2\u2013T7)"),
        Line2D([0], [0], color="#334155", linewidth=1.3, label="DAG dependency"),
        Line2D([0], [0], color="#c0392b", linewidth=1.7, linestyle="--", label="Injected cycle edge"),
    ]
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=4, frameon=False, fontsize=7.1, handlelength=1.8, columnspacing=1.2,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig0_etl_dag_example.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_scaling(scaling_df: pd.DataFrame, fit_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    # Panel (a): Sparse DAGs (d = 4, 16)
    sparse_styles = {
        (4.0, "kahn"): (COL_KAHN, "-", "o", "Kahn (d=4)"),
        (4.0, "dfs"): (COL_DFS, "-", "^", "DFS (d=4)"),
        (16.0, "kahn"): ("#56B4E9", "--", "s", "Kahn (d=16)"),
        (16.0, "dfs"): ("#E69F00", "--", "D", "DFS (d=16)"),
    }
    for (d, alg), (col, ls, mk, lbl) in sparse_styles.items():
        g = scaling_df[(scaling_df["regime"] == "sparse") & (np.isclose(scaling_df["param"], d)) & (scaling_df["algorithm"] == alg)].sort_values("V")
        row = fit_df[(fit_df["regime"] == "sparse") & (np.isclose(fit_df["param"], d)) & (fit_df["algorithm"] == alg)].iloc[0]
        ax1.errorbar(
            g["V"], g["median_sec"] * 1000.0,
            yerr=(g["iqr_sec"] * 1000.0) / 2.0,
            color=col, linestyle=ls, marker=mk, markersize=4.0, linewidth=1.5, capsize=1.8,
            label=f"{lbl} ($b$={row['slope_vs_V']:.2f})",
        )
    # Reference slope = 1 line
    xref = np.array([2e4, 4e5])
    ax1.plot(xref, 0.0005 * xref, color="#666666", linestyle=":", linewidth=1.0, label="Slope 1.0 ($O(V)$)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1_000, 5_000, 10_000, 50_000, 100_000, 500_000])
    ax1.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Vertices $V$ (sparse DAGs, $E \\approx dV$)")
    ax1.set_ylabel("Median runtime (ms)")
    ax1.set_title("(a) Sparse DAG Scaling (CSR)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel (b): Dense DAGs (p = 0.05, 0.25, 0.50)
    dense_styles = {
        (0.05, "kahn"): ("#56B4E9", ":", "s", "Kahn (p=0.05)"),
        (0.05, "dfs"): ("#E69F00", ":", "D", "DFS (p=0.05)"),
        (0.25, "kahn"): (COL_KAHN, "-", "o", "Kahn (p=0.25)"),
        (0.25, "dfs"): (COL_DFS, "-", "^", "DFS (p=0.25)"),
        (0.50, "kahn"): ("#004488", "--", "v", "Kahn (p=0.50)"),
        (0.50, "dfs"): ("#882200", "--", "P", "DFS (p=0.50)"),
    }
    for (p, alg), (col, ls, mk, lbl) in dense_styles.items():
        g = scaling_df[(scaling_df["regime"] == "dense") & (np.isclose(scaling_df["param"], p)) & (scaling_df["algorithm"] == alg)].sort_values("V")
        row = fit_df[(fit_df["regime"] == "dense") & (np.isclose(fit_df["param"], p)) & (fit_df["algorithm"] == alg)].iloc[0]
        ax2.errorbar(
            g["V"], g["median_sec"] * 1000.0,
            yerr=(g["iqr_sec"] * 1000.0) / 2.0,
            color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=1.4, capsize=1.6,
            label=f"{lbl} ($b$={row['slope_vs_V']:.2f})",
        )
    xref2 = np.array([1e3, 7e3])
    ax2.plot(xref2, 1.5e-6 * (xref2 ** 2), color="#666666", linestyle=":", linewidth=1.0, label="Slope 2.0 ($O(V^2)$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([250, 500, 1_000, 2_000, 4_000, 8_000])
    ax2.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Vertices $V$ (dense DAGs, $E \\approx pV^2/2$)")
    ax2.set_ylabel("Median runtime (ms)")
    ax2.set_title("(b) Dense DAG Scaling (CSR)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_sparse_vs_dense_scaling.png", dpi=300)
    plt.close(fig)


def plot_fig2_storage(storage_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    # Use Kahn rows for memory (both algorithms share the exact same graph representation)
    mem_s = storage_df[(storage_df["algorithm"] == "kahn") & (storage_df["regime"] == "sparse")].sort_values("E_csr")
    mem_d = storage_df[(storage_df["algorithm"] == "kahn") & (storage_df["regime"] == "dense")].sort_values("E_csr")

    # Panel (a): Peak RSS and analytical structure bytes vs E
    ax1.plot(mem_s["E_csr"], mem_s["peak_rss_mb_adj"], color=COL_ADJ, marker="s", linewidth=1.6, label="AdjList RSS (sparse, d=16)")
    ax1.plot(mem_d["E_csr"], mem_d["peak_rss_mb_adj"], color=COL_DFS, marker="D", linestyle="--", linewidth=1.5, label="AdjList RSS (dense, p=0.25)")
    ax1.plot(mem_s["E_csr"], mem_s["peak_rss_mb_csr"], color=COL_CSR, marker="o", linewidth=1.6, label="CSR RSS (sparse, d=16)")
    ax1.plot(mem_d["E_csr"], mem_d["peak_rss_mb_csr"], color=COL_GREEN, marker="^", linestyle="--", linewidth=1.5, label="CSR RSS (dense, p=0.25)")
    ax1.plot(mem_s["E_csr"], mem_s["struct_mb_csr"], color="#666666", linestyle=":", linewidth=1.1, label="CSR analytical bytes")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([100_000, 1_000_000, 10_000_000])
    ax1.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Edges $E$")
    ax1.set_ylabel("Memory footprint (MiB)")
    ax1.set_title("(a) Memory Usage: CSR vs. Linked AdjList")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # Panel (b): Normalized cost ns / (V + E) on sparse DAGs (d = 16)
    sp_k = storage_df[(storage_df["regime"] == "sparse") & (storage_df["algorithm"] == "kahn")].sort_values("E_csr")
    sp_d = storage_df[(storage_df["regime"] == "sparse") & (storage_df["algorithm"] == "dfs")].sort_values("E_csr")

    ax2.plot(sp_k["E_csr"], sp_k["ns_per_ve_adj"], color=COL_ADJ, marker="s", linewidth=1.6, label="Kahn (AdjList)")
    ax2.plot(sp_d["E_csr"], sp_d["ns_per_ve_adj"], color=COL_DFS, marker="D", linestyle="--", linewidth=1.5, label="DFS (AdjList)")
    ax2.plot(sp_k["E_csr"], sp_k["ns_per_ve_csr"], color=COL_CSR, marker="o", linewidth=1.6, label="Kahn (CSR)")
    ax2.plot(sp_d["E_csr"], sp_d["ns_per_ve_csr"], color=COL_GREEN, marker="^", linestyle="--", linewidth=1.5, label="DFS (CSR)")

    ax2.set_xscale("log")
    ax2.set_xticks([160_000, 800_000, 1_600_000, 4_000_000, 8_000_000])
    ax2.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Edges $E$ (sparse DAGs, $d = 16$)")
    ax2.set_ylabel("Runtime per unit work (ns / $(V+E)$)")
    ax2.set_title("(b) Traversal Latency: CSR vs. AdjList")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_storage_memory_and_speed.png", dpi=300)
    plt.close(fig)


def plot_fig3_cycles(cyc_sum: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    # Panel (a): Cycle count sweep k in {0, 1, 5, 25, 100, 500}
    cs = cyc_sum[cyc_sum["experiment"] == "count_sweep"].sort_values("k_cycles")
    labels = [str(k) for k in sorted(cs["k_cycles"].unique())]
    x = np.arange(len(labels))
    w = 0.36

    k_rows = cs[cs["algorithm"] == "kahn"].sort_values("k_cycles")
    d_rows = cs[cs["algorithm"] == "dfs"].sort_values("k_cycles")

    b1 = ax1.bar(x - w / 2, k_rows["median_ms"], w, color=COL_KAHN, label="Kahn (BFS in-degree)",
                 yerr=k_rows["iqr_ms"] / 2.0, capsize=2.0, error_kw=dict(lw=0.8, ecolor="#333333"))
    b2 = ax1.bar(x + w / 2, d_rows["median_ms"], w, color=COL_DFS, label="3-color DFS (early exit)",
                 yerr=d_rows["iqr_ms"] / 2.0, capsize=2.0, error_kw=dict(lw=0.8, ecolor="#333333"))

    ax1.set_yscale("log")
    ax1.set_ylim(0.003, 75)
    for bar, v, iq in zip(b1, k_rows["median_ms"], k_rows["iqr_ms"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + iq / 2.0) * 1.16, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0)
    for bar, v, iq in zip(b2, d_rows["median_ms"], d_rows["iqr_ms"]):
        lbl = f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
        ax1.text(bar.get_x() + bar.get_width() / 2, (v + iq / 2.0) * 1.18, lbl, ha="center", va="bottom", fontsize=5.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Injected cycles $k$ ($V=200$k, $d=8$, 15 seeds)")
    ax1.set_ylabel("Median runtime (ms, log scale)")
    ax1.set_title("(a) Runtime vs. Injected Cycle Count")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel (b): Placement sweep (early / middle / late, k=1) — fraction of vertices processed
    ps = cyc_sum[cyc_sum["experiment"] == "placement_sweep"]
    order_p = ["early", "middle", "late"]
    xp = np.arange(len(order_p))
    kp = [float(ps[(ps["placement"] == p) & (ps["algorithm"] == "kahn")]["median_frac_proc"].iloc[0]) * 100.0 for p in order_p]
    dp = [float(ps[(ps["placement"] == p) & (ps["algorithm"] == "dfs")]["median_frac_proc"].iloc[0]) * 100.0 for p in order_p]

    bars_k = ax2.bar(xp - w / 2, kp, w, color=COL_KAHN, label="Kahn (peels acyclic prefix)")
    bars_d = ax2.bar(xp + w / 2, dp, w, color=COL_DFS, label="3-color DFS (stops at back-edge)")

    for bar, v in zip(bars_k, kp):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for bar, v in zip(bars_d, dp):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)

    ax2.set_ylim(0, 134)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["Early\n(0-20%)", "Middle\n(40-60%)", "Late\n(80-100%)"])
    ax2.set_xlabel("Cycle rank band in topological order ($k=1$)")
    ax2.set_ylabel("Vertices processed (%)")
    ax2.set_title("(b) Work Before Detection vs. Placement")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cycle_detection.png", dpi=300)
    plt.close(fig)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    scaling_raw = pd.read_csv(RAW_DIR / "scaling_csr.csv")
    storage_raw = pd.read_csv(RAW_DIR / "storage_comparison.csv")
    cycles_raw = pd.read_csv(RAW_DIR / "cycle_detection.csv")

    scaling_df, fit_df = summarize_scaling(scaling_raw)
    storage_sum = summarize_storage(storage_raw)
    cycles_sum = summarize_cycles(cycles_raw)

    fit_df.to_csv(PROC_DIR / "scaling_summary.csv", index=False)
    storage_sum.to_csv(PROC_DIR / "storage_summary.csv", index=False)
    cycles_sum.to_csv(PROC_DIR / "cycles_summary.csv", index=False)

    plot_fig0_etl_dag()
    plot_fig1_scaling(scaling_df, fit_df)
    plot_fig2_storage(storage_sum)
    plot_fig3_cycles(cycles_sum)

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    print("\n=== CSR Scaling Summary ===")
    print(fit_df.to_string(index=False))

    print("\n=== Storage Summary (CSR vs Linked AdjList) ===")
    cols = [
        "regime", "V", "E_csr", "algorithm",
        "struct_mb_csr", "struct_mb_adj", "struct_ratio_adj_over_csr",
        "peak_rss_mb_csr", "peak_rss_mb_adj", "rss_ratio_adj_over_csr",
        "ns_per_ve_csr", "ns_per_ve_adj", "time_ratio_adj_over_csr",
    ]
    print(storage_sum[cols].to_string(index=False))

    print("\n=== Cycle Detection Summary ===")
    print(cycles_sum.to_string(index=False))


if __name__ == "__main__":
    main()
