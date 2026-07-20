"""Plot monthly within-year and cross-year input validation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WITHIN_YEAR = ROOT / "results" / "trd_input_validation" / "monthly_validation.csv"
CROSS_YEAR = (
    ROOT
    / "results"
    / "trd_cross_year_validation"
    / "cross_year_2024_2025_monthly.csv"
)
OUTPUT = ROOT / "figures" / "fig_input_validation"


def main() -> None:
    within = pd.read_csv(WITHIN_YEAR).sort_values("month")
    cross = pd.read_csv(CROSS_YEAR).sort_values("month")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25), constrained_layout=True)
    colors = {"within": "#222222", "cross": "#147D92"}
    markers = {"within": "o", "cross": "s"}

    axes[0].plot(
        within["month"],
        within["spearman_previous_to_current"],
        color=colors["within"],
        marker=markers["within"],
        linewidth=1.6,
        markersize=4,
        label="Adjacent month",
    )
    axes[0].plot(
        cross["month"],
        cross["spearman_reference_to_current"],
        color=colors["cross"],
        marker=markers["cross"],
        linewidth=1.6,
        markersize=4,
        label="Same month, previous year",
    )
    axes[0].set_ylabel("Spearman rank correlation")
    axes[0].set_ylim(0.84, 0.94)
    axes[0].set_title("(a) Lane-intensity ranking")

    axes[1].plot(
        within["month"],
        within["top_10pct_previous_actual_cargo_share"],
        color=colors["within"],
        marker=markers["within"],
        linewidth=1.6,
        markersize=4,
        label="Adjacent month",
    )
    axes[1].plot(
        cross["month"],
        cross["top_10pct_reference_actual_cargo_share"],
        color=colors["cross"],
        marker=markers["cross"],
        linewidth=1.6,
        markersize=4,
        label="Same month, previous year",
    )
    axes[1].set_ylabel("Current cargo share")
    axes[1].set_ylim(0.72, 0.92)
    axes[1].set_title("(b) Top-decile concentration")

    def annotate_endpoints(axis, data, x_col, y_col, color, fmt="{:.3f}") -> None:
        for index in (data.index[0], data.index[-1]):
            x_value = data.loc[index, x_col]
            y_value = data.loc[index, y_col]
            y_offset = 7 if index == data.index[-1] else -12
            axis.annotate(
                fmt.format(y_value),
                (x_value, y_value),
                xytext=(0, y_offset),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=6.6,
                color=color,
            )

    annotate_endpoints(axes[0], within, "month", "spearman_previous_to_current", colors["within"])
    annotate_endpoints(axes[0], cross, "month", "spearman_reference_to_current", colors["cross"])
    annotate_endpoints(axes[1], within, "month", "top_10pct_previous_actual_cargo_share", colors["within"])
    annotate_endpoints(axes[1], cross, "month", "top_10pct_reference_actual_cargo_share", colors["cross"])

    for axis in axes:
        axis.set_xlabel("Month of 2025")
        axis.set_xticks(range(1, 13))
        axis.grid(axis="y", color="#D8D8D8", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
