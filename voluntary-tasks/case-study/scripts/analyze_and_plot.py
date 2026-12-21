#!/usr/bin/env python3
"""
Processes raw CSV outputs from medical_bench and generates:
  - data/processed/window_summary.csv
  - data/processed/patient_summary.csv
  - data/processed/tradeoffs_summary.csv
  - report/figures/fig1_architecture.png
  - report/figures/fig2_latency_and_throughput.png
  - report/figures/fig3_tradeoffs_and_memory.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "report" / "figures"

# Colorblind-safe palette (Okabe-Ito)
COL_LATE = "#D55E00"
COL_EARLY = "#0072B2"
COL_GREEN = "#009E73"
COL_AMBER = "#E69F00"
COL_SLATE = "#334155"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 9.2,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.5,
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


def plot_fig1_architecture() -> None:
    """Clean left-to-right tiered streaming & storage architecture for Case 2."""
    fig, ax = plt.subplots(figsize=(8.6, 3.35))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0.05, 3.72)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str,
                 fc: str, ec: str, title_color: str = "#0f172a") -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                fontsize=7.9, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=6.5, color="#334155", linespacing=1.22, zorder=3)

    def draw_arrow(p1: tuple[float, float], p2: tuple[float, float],
                   color: str = "#475569", ls: str = "-", lw: float = 1.35,
                   rad: float = 0.0, label: str = "", lx: float = 0.0, ly: float = 0.0) -> None:
        arr = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linestyle=ls, linewidth=lw,
            shrinkA=2.0, shrinkB=2.5, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=6.1, color=color,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=5)

    # Subtle lane labels
    lane_hot = FancyBboxPatch(
        (5.78, 1.98), 4.22, 1.28,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#eff6ff", edgecolor="#bfdbfe", linewidth=0.9, zorder=0,
    )
    ax.add_patch(lane_hot)
    ax.text(7.89, 3.10, "Hot Critical-Alert Path (synchronous, O(1) read)",
            ha="center", va="center", fontsize=6.9, color="#1d4ed8", fontweight="bold")

    lane_cold = FancyBboxPatch(
        (5.78, 0.25), 4.22, 1.28,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.9, zorder=0,
    )
    ax.add_patch(lane_cold)
    ax.text(7.89, 1.37, "Cold Durable Path (asynchronous, audit & backfill)",
            ha="center", va="center", fontsize=6.9, color="#475569", fontweight="bold")

    # Main ingestion stages
    draw_box(0.05, 1.22, 1.55, 1.12, "Wearables &\nEdge Filter",
             "1 Hz HR, SpO2, SBP\ndedup + range check", "#f1f5f9", "#64748b")
    draw_box(2.00, 1.22, 1.55, 1.12, "Stream Broker\n(Partitioned)",
             "Keyed by patient_id\nordered per-patient log", "#fef3c7", "#b45309")
    draw_box(3.95, 1.22, 1.60, 1.12, "Stream Processor\n(Early Binding)",
             "O(1) running sums\nwatermark slot patch", "#e0f2fe", "#0369a1")

    # Hot path boxes
    draw_box(5.95, 2.08, 1.82, 0.88, "Hot State Store\n(In-Memory KV)",
             "72 B/patient (~1.7 MiB/25k)\nalert index + TTL + version", "#dbeafe", "#1d4ed8")
    draw_box(8.12, 2.08, 1.72, 0.88, "Alert Dispatcher\n(Priority Queue)",
             "Clinician & family push\nheartbeat / stale check", "#dcfce7", "#15803d")

    # Cold path boxes
    draw_box(5.95, 0.35, 1.82, 0.88, "Time-Series DB\n& WAL Archive",
             "Append-only raw stream\nfailover & clinical audit", "#f1f5f9", "#475569")
    draw_box(8.12, 0.35, 1.72, 0.88, "Offline Analytics\n& Rule Rebuild",
             "O(P*W) async backfill\nnew thresholds/windows", "#fff7ed", "#c2410c")

    # Forward arrows
    draw_arrow((1.62, 1.78), (1.98, 1.78))
    draw_arrow((3.57, 1.78), (3.93, 1.78))
    draw_arrow((5.57, 1.98), (5.93, 2.48), color="#1d4ed8", label="upsert", lx=5.68, ly=2.55)
    draw_arrow((7.79, 2.52), (8.10, 2.52), color="#1d4ed8")
    draw_arrow((5.57, 1.56), (5.93, 0.86), color="#475569", label="async", lx=5.66, ly=1.08)
    draw_arrow((7.79, 0.79), (8.10, 0.79), color="#475569")

    # Edge hard-threshold bypass arrow arching cleanly over top of both lanes
    draw_arrow(
        (0.82, 2.38), (8.98, 2.98),
        color="#c0392b", ls="--", lw=1.55, rad=-0.20,
        label="Edge hard-threshold bypass (SpO2 < 90%, HR > 130 bpm)",
        lx=4.55, ly=3.55,
    )

    # Async backfill arrow going cleanly through the middle gap between lanes
    draw_arrow(
        (8.62, 1.26), (7.18, 2.05),
        color="#c2410c", ls=":", lw=1.55, rad=0.0,
        label="versioned swap after backfill",
        lx=7.90, ly=1.74,
    )

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_window_scaling(win_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    late = win_df[win_df["engine"] == "late"].sort_values("W")
    early = win_df[win_df["engine"] == "early"].sort_values("W")
    ws = [60, 300, 900, 1800, 3600]

    # Panel (a): Per-event ingest+eval latency (p50 & p99)
    ax1.plot(late["W"], late["p99_us"], color=COL_LATE, linestyle="--", marker="s", markersize=4.0, linewidth=1.5, label="Late p99 ($O(W)$)")
    ax1.plot(late["W"], late["p50_us"], color=COL_LATE, linestyle="-", marker="o", markersize=4.3, linewidth=1.7, label="Late p50 ($O(W)$)")
    ax1.plot(early["W"], early["p99_us"], color=COL_EARLY, linestyle="--", marker="^", markersize=4.2, linewidth=1.5, label="Early p99 ($O(1)$)")
    ax1.plot(early["W"], early["p50_us"], color=COL_EARLY, linestyle="-", marker="D", markersize=3.8, linewidth=1.7, label="Early p50 ($O(1)$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(ws)
    ax1.set_xticklabels([str(w) for w in ws])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Sliding window size $W$ (seconds at 1 Hz)")
    ax1.set_ylabel("Per-event latency ($\\mu$s)")
    ax1.set_title("(a) Ingest & Alert Evaluation Latency")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel (b): Sustained throughput (max 1 Hz patients on 1 core)
    ax2.plot(early["W"], early["throughput_eps"], color=COL_EARLY, marker="D", markersize=4.0, linewidth=1.7, label="Early Binding ($O(1)$)")
    ax2.plot(late["W"], late["throughput_eps"], color=COL_LATE, marker="o", markersize=4.3, linewidth=1.7, label="Late Binding ($O(W)$)")

    ax2.axhline(100_000, color="#666666", linestyle=":", linewidth=1.1)
    ax2.text(64, 125_000, "100k 1 Hz patients", fontsize=6.9, color="#475569")
    ax2.axhline(10_000, color="#888888", linestyle="--", linewidth=1.0)
    ax2.text(3500, 12_500, "10k 1 Hz patients", fontsize=6.9, color="#475569", ha="right")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(ws)
    ax2.set_xticklabels([str(w) for w in ws])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax2.set_xlabel("Sliding window size $W$ (seconds at 1 Hz)")
    ax2.set_ylabel("Throughput (events/s, single core)")
    ax2.set_title("(b) Sustained 1 Hz Patient Capacity")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_latency_and_throughput.png", dpi=300)
    plt.close(fig)


def plot_fig3_tradeoffs(pat_df: pd.DataFrame, trade_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.55))

    # Panel (a): Hot state vs full window ring & peak RSS (W = 900)
    early_p = pat_df[pat_df["engine"] == "early"].sort_values("P")
    late_p = pat_df[pat_df["engine"] == "late"].sort_values("P")
    ps_ticks = [100, 500, 1_000, 5_000, 10_000, 25_000]

    ax1.plot(early_p["P"], early_p["peak_rss_mb"], color=COL_AMBER, marker="s", markersize=4.0, linewidth=1.6, label="Early total RSS (hot + ring)")
    ax1.plot(late_p["P"], late_p["ring_history_mb"], color=COL_LATE, linestyle="--", marker="o", markersize=3.8, linewidth=1.5, label="Raw window ring ($W$=900)")
    ax1.plot(early_p["P"], early_p["hot_state_mb"], color=COL_EARLY, marker="^", markersize=4.3, linewidth=1.8, label="Hot state only (72 B/patient)")
    ax1.axhline(16.0, color="#666666", linestyle=":", linewidth=1.0)
    ax1.text(115, 19.5, "M4 P-core L2 (16 MiB)", fontsize=6.7, color="#475569")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(ps_ticks)
    ax1.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Active patients $P$ ($W = 900$ s)")
    ax1.set_ylabel("Memory footprint (MiB)")
    ax1.set_title("(a) Hot State vs. Full-Window Storage")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # Panel (b): Rule-change rebuild time O(P*W) vs P
    reb = trade_df[(trade_df["experiment"] == "rebuild") & (trade_df["mode"] == "early")]
    styles = {
        300: (COL_GREEN, "-", "o", "Early rebuild ($W=300$ s)"),
        900: (COL_EARLY, "-", "s", "Early rebuild ($W=900$ s)"),
        1800: (COL_LATE, "-", "^", "Early rebuild ($W=1800$ s)"),
    }
    for W, (col, ls, mk, lbl) in styles.items():
        g = reb[reb["W"] == W].sort_values("P")
        ax2.plot(g["P"], g["median_ms"], color=col, linestyle=ls, marker=mk, markersize=4.0, linewidth=1.6, label=lbl)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(ps_ticks)
    ax2.xaxis.set_major_formatter(FuncFormatter(fmt_si))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Active patients $P$")
    ax2.set_ylabel("State-rebuild time (ms)")
    ax2.set_title("(b) Rule-Change Backfill Cost (Early Binding)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_tradeoffs_and_memory.png", dpi=300)
    plt.close(fig)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    win_df = pd.read_csv(RAW_DIR / "window_scaling.csv")
    pat_df = pd.read_csv(RAW_DIR / "patient_scaling.csv")
    trade_df = pd.read_csv(RAW_DIR / "early_binding_tradeoffs.csv")

    # Build window comparison summary
    late_w = win_df[win_df["engine"] == "late"].set_index("W")
    early_w = win_df[win_df["engine"] == "early"].set_index("W")
    ws_rows = []
    for W in sorted(win_df["W"].unique()):
        l = late_w.loc[W]
        e = early_w.loc[W]
        ws_rows.append({
            "W": int(W),
            "late_p50_us": float(l["p50_us"]),
            "late_p99_us": float(l["p99_us"]),
            "early_p50_us": float(e["p50_us"]),
            "early_p99_us": float(e["p99_us"]),
            "p50_speedup": float(l["p50_us"]) / float(e["p50_us"]),
            "p99_speedup": float(l["p99_us"]) / float(e["p99_us"]),
            "late_tput_eps": float(l["throughput_eps"]),
            "early_tput_eps": float(e["throughput_eps"]),
            "tput_speedup": float(e["throughput_eps"]) / float(l["throughput_eps"]),
            "late_qp50_ns": float(l["query_p50_ns"]),
            "early_qp50_ns": float(e["query_p50_ns"]),
            "query_speedup": float(l["query_p50_ns"]) / max(float(e["query_p50_ns"]), 1.0),
            "alerts_critical": int(e["alerts_critical"]),
        })
    win_sum = pd.DataFrame(ws_rows)
    win_sum.to_csv(PROC_DIR / "window_summary.csv", index=False)
    pat_df.to_csv(PROC_DIR / "patient_summary.csv", index=False)
    trade_df.to_csv(PROC_DIR / "tradeoffs_summary.csv", index=False)

    plot_fig1_architecture()
    plot_fig2_window_scaling(win_df)
    plot_fig3_tradeoffs(pat_df, trade_df)

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    print("\n=== Window Scaling Summary ===")
    print(win_sum.to_string(index=False))

    print("\n=== Patient Scaling & Memory Summary (W=900) ===")
    print(pat_df[["engine", "P", "p50_us", "p99_us", "query_p50_ns", "hot_state_mb", "ring_history_mb", "peak_rss_mb"]].to_string(index=False))

    print("\n=== Out-of-Order Summary ===")
    print(trade_df[trade_df["experiment"] == "ooo"].to_string(index=False))

    print("\n=== Rebuild Cost Summary (Early Binding, ms) ===")
    print(trade_df[(trade_df["experiment"] == "rebuild") & (trade_df["mode"] == "early")][["P", "W", "median_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
