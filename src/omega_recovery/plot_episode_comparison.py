"""Plot saved results for the two data-backed aviation episodes.

This script reads completed CSV and JSON files. It does not construct or solve
any optimization model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"
FIGURES = ROOT / "figures"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def budget_curve(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    selected: dict[float, float] = {}
    for row in rows:
        if row["access_setting"]:
            continue
        budget = float(row["demand_budget"])
        capacity_budget = float(row["capacity_budget"])
        target = float(row["service_target"])
        if abs(budget - capacity_budget) < 1e-9 and abs(target - 0.8) < 1e-9:
            selected.setdefault(budget, float(row["extensive_objective"]))
    budgets = np.array(sorted(selected))
    costs = np.array([selected[value] for value in budgets])
    return budgets, costs


def annotate_series(axis: plt.Axes, x: np.ndarray, values: np.ndarray, offset: int) -> None:
    vertical_alignment = "bottom" if offset > 0 else "top"
    for x_value, value in zip(x, values):
        axis.annotate(
            f"{value:.3f}",
            xy=(x_value, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=6.4,
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    january_csv: Path,
    january_json: Path,
    february_csv: Path,
    february_json: Path,
    output_dir: Path,
) -> None:
    january_rows = read_rows(january_csv)
    february_rows = read_rows(february_csv)
    january_data = read_json(january_json)
    february_data = read_json(february_json)
    jan_budget, jan_cost = budget_curve(january_rows)
    feb_budget, feb_cost = budget_curve(february_rows)
    thresholds = [
        january_data["capacity_threshold"]["capacity_threshold"],
        february_data["capacity_threshold"]["capacity_threshold"],
    ]
    labels = ["Jan 9\nAUS--DFW", "Feb 2\nLAS--RNO"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.24, top=0.92, wspace=0.38)
    colors = {"January 2025": "#1f4e79", "February 2025": "#c55a11"}

    axes[0].plot(
        jan_budget,
        jan_cost,
        marker="o",
        linewidth=1.6,
        markersize=4.8,
        color=colors["January 2025"],
        label="January 2025",
    )
    axes[0].plot(
        feb_budget,
        feb_cost,
        marker="s",
        linewidth=1.6,
        markersize=4.8,
        color=colors["February 2025"],
        label="February 2025",
    )
    annotate_series(axes[0], jan_budget, jan_cost, 7)
    annotate_series(axes[0], feb_budget, feb_cost, -9)
    axes[0].set_xlabel(r"Common uncertainty budget $\Gamma$")
    axes[0].set_ylabel(r"Worst-case emissions (kg CO$_2$e)")
    axes[0].set_xticks(jan_budget)
    axes[0].set_title("(a) Episode-specific robustness price", pad=8)
    axes[0].grid(axis="y", color="#d9d9d9", linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=2.0,
        columnspacing=1.4,
    )

    bars = axes[1].bar(
        np.arange(len(labels)),
        thresholds,
        width=0.52,
        color=[colors["January 2025"], colors["February 2025"]],
        edgecolor="white",
        linewidth=0.7,
    )
    axes[1].set_xticks(np.arange(len(labels)), labels)
    axes[1].set_ylabel("Critical residual-capacity factor")
    axes[1].set_ylim(0, max(thresholds) * 1.55)
    axes[1].set_title("(b) Capacity threshold", pad=8)
    axes[1].grid(axis="y", color="#d9d9d9", linewidth=0.6)
    for bar, value in zip(bars, thresholds):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + max(thresholds) * 0.06,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=9)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
        axis.title.set_size(10)

    save(fig, output_dir, "air_episode_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--january-csv",
        type=Path,
        default=RESULTS / "counterfactuals_jan2025_emissions_v2.csv",
    )
    parser.add_argument(
        "--january-json",
        type=Path,
        default=RESULTS / "counterfactuals_jan2025_emissions_v2.json",
    )
    parser.add_argument(
        "--february-csv",
        type=Path,
        default=RESULTS / "counterfactuals_feb2025_emissions.csv",
    )
    parser.add_argument(
        "--february-json",
        type=Path,
        default=RESULTS / "counterfactuals_feb2025_emissions.json",
    )
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    plot_comparison(
        args.january_csv,
        args.january_json,
        args.february_csv,
        args.february_json,
        args.output_dir,
    )
    print(f"Wrote episode comparison figure to {args.output_dir}")


if __name__ == "__main__":
    main()
