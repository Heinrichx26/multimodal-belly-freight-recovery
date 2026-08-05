"""Create manuscript figures from saved aviation counterfactual results.

The script deliberately performs no optimization. It reads a completed CSV
result file and writes vector and raster figure assets for the manuscript.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "results"
    / "omega_air_case"
    / "counterfactuals_jan2025_emissions_v2.csv"
)
DEFAULT_OUTPUT = ROOT / "figures"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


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
            fontsize=7,
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_first(
    rows: list[dict[str, str]],
    predicate,
    key: tuple[str, ...],
) -> dict[tuple[str, ...], dict[str, str]]:
    selected: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        if predicate(row):
            row_key = tuple(row[field] for field in key)
            selected.setdefault(row_key, row)
    return selected


def plot_frontiers(rows: list[dict[str, str]], output_dir: Path) -> None:
    budget_rows = select_first(
        rows,
        lambda row: (
            row["access_setting"] == ""
            and abs(number(row, "service_target") - 0.8) < 1e-9
            and abs(number(row, "demand_budget") - number(row, "capacity_budget"))
            < 1e-9
        ),
        ("demand_budget", "capacity_budget"),
    )
    target_rows = select_first(
        rows,
        lambda row: (
            row["access_setting"] == ""
            and abs(number(row, "demand_budget") - 1.0) < 1e-9
            and abs(number(row, "capacity_budget") - 1.0) < 1e-9
        ),
        ("service_target",),
    )

    budget_keys = sorted(budget_rows, key=lambda item: float(item[0]))
    target_keys = sorted(target_rows, key=lambda item: float(item[0]))
    budgets = np.array([float(key[0]) for key in budget_keys])
    budget_costs = np.array(
        [number(budget_rows[key], "extensive_objective") for key in budget_keys]
    )
    targets = np.array([float(key[0]) for key in target_keys])
    target_costs = np.array(
        [number(target_rows[key], "extensive_objective") for key in target_keys]
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0))
    fig.subplots_adjust(wspace=0.34)
    line_color = "#1f4e79"
    point_color = "#c55a11"

    axes[0].plot(
        budgets,
        budget_costs,
        color=line_color,
        linewidth=1.6,
        marker="o",
        markersize=4.8,
        markerfacecolor=point_color,
        markeredgecolor="white",
        markeredgewidth=0.7,
    )
    axes[0].set_xlabel(r"Common uncertainty budget $\Gamma$")
    axes[0].set_ylabel(r"Worst-case emissions (kg CO$_2$e)")
    axes[0].set_xticks(budgets)
    axes[0].set_xlim(budgets.min() - 0.18, budgets.max() + 0.18)
    axes[0].set_ylim(budget_costs.min() - 0.035, budget_costs.max() + 0.035)
    axes[0].set_title("(a) Robustness price", pad=8)
    axes[0].grid(axis="y", color="#d9d9d9", linewidth=0.6)
    annotate_series(axes[0], budgets, budget_costs, 7)

    axes[1].plot(
        targets,
        target_costs,
        color=line_color,
        linewidth=1.6,
        marker="o",
        markersize=4.8,
        markerfacecolor=point_color,
        markeredgecolor="white",
        markeredgewidth=0.7,
    )
    axes[1].set_xlabel("Required recovery share")
    axes[1].set_ylabel(r"Worst-case emissions (kg CO$_2$e)")
    axes[1].set_xticks(targets)
    axes[1].set_xlim(targets.min() - 0.035, targets.max() + 0.035)
    axes[1].set_ylim(0, target_costs.max() * 1.12)
    axes[1].set_title("(b) Recovery-target frontier", pad=8)
    axes[1].grid(axis="y", color="#d9d9d9", linewidth=0.6)
    annotate_series(axes[1], targets, target_costs, 7)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=9)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
        axis.title.set_size(10)

    save_figure(fig, output_dir, "counterfactual_frontiers")


def plot_access(rows: list[dict[str, str]], output_dir: Path) -> None:
    access_rows = [row for row in rows if row["access_setting"]]
    order = ["all_access", "without_ground_connection", "without_belly_flights"]
    labels = ["All modes", "No ground", "No belly flights"]
    lookup = {row["access_setting"]: row for row in access_rows}
    costs = np.array([number(lookup[key], "extensive_objective") for key in order])
    recovery = np.array(
        [number(lookup[key], "minimum_recovery_rate") for key in order]
    )

    fig, axis = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(labels))
    bars = axis.bar(
        x,
        costs,
        width=0.56,
        color=["#1f4e79", "#70ad47", "#c55a11"],
        edgecolor="white",
        linewidth=0.7,
    )
    axis.set_xticks(x, labels)
    axis.set_ylabel(r"Worst-case emissions (kg CO$_2$e)")
    axis.set_ylim(0, max(costs) * 1.24)
    axis.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=9)
    axis.xaxis.label.set_size(9)
    axis.yaxis.label.set_size(9)

    for bar, cost, rate in zip(bars, costs, recovery):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            cost + max(costs) * 0.035,
            f"{cost:.3f}\n({rate:.2f} recovery)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    save_figure(fig, output_dir, "counterfactual_access")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = load_rows(args.input)
    if not rows:
        raise ValueError(f"No result rows found in {args.input}")
    plot_frontiers(rows, args.output_dir)
    plot_access(rows, args.output_dir)
    print(f"Wrote counterfactual figures to {args.output_dir}")


if __name__ == "__main__":
    main()
