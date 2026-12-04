"""Plot the frozen MultiHop-RAG held-out retrieval comparison."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/metrics/final_research/heldout_retrieval_comparison.csv"
OUTPUT = ROOT / "results/figures/heldout_retrieval_comparison"
CAPACITIES = (32, 64, 128)
METHODS = (
    ("bm25", "BM25", "#4b4b4b", "X", (0, (7, 3))),
    ("control_flat_bge", "Flat BGE", "#88549c", "v", (0, (5, 2, 1, 2))),
    ("control_flat_hybrid", "Flat Hybrid", "#a66500", "D", (0, (1, 2))),
    ("fast", "HHSI-Fast", "#006da8", "o", "-"),
    ("balanced", "HHSI-Balanced", "#00836b", "s", (0, (3, 2))),
    ("compact", "HHSI-Compact", "#c74f22", "^", (0, (5, 2, 1, 2, 1, 2))),
)
PANELS = (
    ("recall", "Recall (%)", (65, 94), 5, True),
    ("mrr", "MRR", (0.35, 0.60), 0.05, False),
    ("all_hop_coverage", "All-Hop Coverage (%)", (38, 82), 10, True),
)


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        data = {
            (row["configuration"], int(row["capacity"])): row
            for row in csv.DictReader(stream)
        }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.15), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.987, bottom=0.31, top=0.94, wspace=0.46)
    positions = range(len(CAPACITIES))

    for panel, ax, (field, label, limits, step, percent) in zip("abc", axes, PANELS):
        for key, name, color, marker, linestyle in METHODS:
            scale = 100 if percent else 1
            values = [float(data[key, k][field]) * scale for k in CAPACITIES]
            ax.plot(
                positions, values, label=name, color=color, marker=marker,
                linestyle=linestyle, linewidth=1.55, markersize=5.1,
                markerfacecolor="white", markeredgewidth=1.15,
            )
        ax.set(xlim=(-0.14, 2.14), ylim=limits, xlabel="Retrieval capacity",
               ylabel=label, xticks=list(positions), xticklabels=CAPACITIES)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100, decimals=0, symbol="") if percent
            else StrMethodFormatter("{x:.2f}")
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dadada", linewidth=0.6)
        ax.tick_params(direction="out", length=3, width=0.7, pad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
        ax.text(0.02, 0.98, f"({panel})", transform=ax.transAxes,
                va="top", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=6, frameon=False, handlelength=2.8, columnspacing=1.35)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
