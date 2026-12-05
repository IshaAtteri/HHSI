"""Plot frozen index sizes and held-out MultiHop-RAG retrieval efficiency."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"
OUTPUT = ROOT / "results/figures/computational_efficiency"
CAPACITY = "128"
METHODS = (
    ("control_flat_bge", "control_flat_bge", "Flat BGE", "#88549c"),
    ("control_flat_hybrid", "control_flat_hybrid", "Flat Hybrid", "#a66500"),
    ("fast", "int8_fast_semantic_all", "HHSI-Fast", "#006da8"),
    ("balanced", "unified_residual4", "HHSI-Balanced", "#00836b"),
    ("compact", "unified_packed4", "HHSI-Compact", "#c74f22"),
)


def load_capacity_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["capacity"] == CAPACITY]
    by_method = {row["configuration"]: row for row in rows}
    if len(rows) != len(by_method):
        raise ValueError(f"Duplicate capacity-{CAPACITY} method in {path}")
    return by_method


def draw_panel(ax, values, title, decimals, colors):
    bars = ax.bar(range(len(values)), values, width=0.70, color=colors, zorder=3)
    ax.set_title(title, loc="left", fontsize=10, fontweight="semibold", pad=9)
    ax.set(ylim=(0, max(values) * 1.27), xlim=(-0.54, len(values) - 0.46), xticks=[])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", linewidth=0.6, color="#dddddd")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=3, width=0.7)
    for bar, value, (profile, _, _, _) in zip(bars, values, METHODS):
        reduction = 100 * (1 - value / values[0])
        label = f"{value:,.{decimals}f}"
        if profile in {"fast", "balanced", "compact"} and reduction > 0:
            label += f"\n−{reduction:.1f}%"
        ax.annotate(
            label, (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.1, linespacing=1.25,
        )


def main():
    sizes = load_capacity_rows(METRICS / "final_research/architecture_comparison.csv")
    heldout = load_capacity_rows(METRICS / "heldout_evaluation/efficiency_metrics.csv")
    timing_rows = [heldout[profile] for profile, _, _, _ in METHODS]
    if any(row["questions"] != "1578" for row in timing_rows):
        raise ValueError("Expected the 1,578-question held-out workload for every method")

    panels = [
        ([int(sizes[key]["retrieval_bytes"]) / 2**20 for _, key, _, _ in METHODS],
         "(a) Serialized index (MiB)", 4),
        ([float(row["median_retrieval_ms"]) for row in timing_rows],
         "(b) Median retrieval (ms)", 4),
    ]
    counts = [row.get("mean_accessible_passages") for row in timing_rows]
    if all(counts):
        panels.append(([float(count) for count in counts],
                       "(c) Mean passages evaluated", 2))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    colors = [color for _, _, _, color in METHODS]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.45 * len(panels), 2.95),
                             facecolor="white")
    fig.subplots_adjust(left=0.066 if len(panels) == 3 else 0.09, right=0.985,
                        top=0.875, bottom=0.24, wspace=0.32)
    for ax, (values, title, decimals) in zip(axes, panels):
        draw_panel(ax, values, title, decimals, colors)
    handles = [Patch(facecolor=color, label=name) for _, _, name, color in METHODS]
    fig.legend(handles=handles, ncols=len(METHODS), frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.08), columnspacing=1.6)
    fig.text(0.5, 0.035, "Percentages show reductions relative to Flat BGE.",
             ha="center", fontsize=8)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
