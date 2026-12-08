"""Plots of the results with on axis the fraction of comparisons.
Curves are averages over the bootstraps per (b, r) setting.
"""

import matplotlib.pyplot as plt
import pandas as pd

COLOURS = {"MSMP+": "#eb6834", "RMW": "#1baf7a", "RMW-Q": "#2a78d6"}
MARKERS = {"MSMP+": "s", "RMW": "^", "RMW-Q": "v"}
LABELS = {
    "pc": "Pair completeness (PC)", "pq": "Pair quality (PQ)", "f1_star": "F1*",
    "precision": "Precision", "recall": "Recall", "f1": "F1",
}
REFERENCE_COLOUR = "#1f1f1e"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
MIN_CANDIDATES = 50  # points with fewer candidate pairs (on average) are left out


def plot_curves(
    curves: pd.DataFrame,
    metrics: tuple[str, ...],
    reference: dict[str, float] | None = None,
) -> plt.Figure:
    """One panel is one metric and one line is one configuration, x-axis is log-scaled .
    Curves contain the mean curves: column config, fraction, n_candidates and also the metric. 
    Reference maps metric to all pair value, given as dotted constant line.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.0))
    for ax, metric in zip(axes, metrics):
        for config in COLOURS:
            rows = curves[(curves["config"] == config) & (curves["n_candidates"] >= MIN_CANDIDATES)]
            rows = rows.sort_values("fraction")
            ax.plot(rows["fraction"], rows[metric], color=COLOURS[config], marker=MARKERS[config],
                    linestyle="--" if config == "MSMP+" else "-", linewidth=2, markersize=5, label=config)
        if reference is not None and metric in reference:
            ax.axhline(reference[metric], color=REFERENCE_COLOUR, linestyle=":", linewidth=1.2,
                       label="all pairs (no LSH)")
        ax.set_title(LABELS[metric], fontsize=11)
        ax.set_xlabel("Fraction of comparisons (log scale)", color=TEXT_SECONDARY)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
