"""Plot the saved full-year aviation validation results.

The script only reads the completed CSV file.  It never constructs or solves
an optimization model, which keeps figure generation independent of the
experiment run.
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
DEFAULT_INPUT = ROOT / "results" / "omega_air_case" / "full_year_2025.csv"
DEFAULT_OUTPUT = ROOT / "figures"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def compact_value(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def annotate_series(
    axis: plt.Axes,
    x: np.ndarray,
    values: np.ndarray,
    formatter,
    color: str,
    offset: int | list[int],
    fontsize: float = 5.6,
) -> None:
    for index, (x_value, value) in enumerate(zip(x, values)):
        point_offset = offset[index] if isinstance(offset, list) else offset
        vertical_alignment = "bottom" if point_offset > 0 else "top"
        axis.annotate(
            formatter(float(value)),
            xy=(x_value, value),
            xytext=(0, point_offset),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=fontsize,
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.1, foreground="white")],
        )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_full_year(rows: list[dict[str, str]], output_dir: Path) -> None:
    rows = sorted(rows, key=lambda row: int(row["month"]))
    months = np.array([int(row["month"]) for row in rows])
    month_labels = [f"{month:02d}" for month in months]
    worst = np.array([number(row, "extensive_objective") for row in rows])
    mean = np.array([number(row, "mean_scenario_cost") for row in rows])
    demand = np.array([number(row, "demand_short_tons") for row in rows])
    target = np.array([number(row, "service_target") for row in rows])
    intensity = worst / (target * demand)
    thresholds = np.array([number(row, "capacity_threshold") for row in rows])
    paths = np.array([number(row, "paths") for row in rows])
    scenarios = np.array([number(row, "scenarios") for row in rows])
    extensive_time = np.array([number(row, "extensive_seconds") for row in rows])
    benders_time = np.array([number(row, "benders_seconds") for row in rows])

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.35))
    fig.subplots_adjust(wspace=0.34, hspace=0.46)
    axis_a, axis_b, axis_c, axis_d = axes.ravel()
    blue = "#1f4e79"
    orange = "#c55a11"
    green = "#548235"
    grey = "#7f7f7f"
    x = np.arange(len(months))

    axis_a.semilogy(x, worst, marker="o", linewidth=1.5, markersize=4.2, color=blue, label="Worst case")
    axis_a.semilogy(x, mean, marker="s", linewidth=1.3, markersize=3.8, color=orange, label="Scenario mean")
    axis_a.set_ylim(min(worst.min(), mean.min()) * 0.64, max(worst.max(), mean.max()) * 1.42)
    annotate_series(axis_a, x, worst, compact_value, blue, 7)
    annotate_series(axis_a, x, mean, compact_value, orange, -8)
    axis_a.set_ylabel(r"Recovery emissions (kg CO$_2$e)")
    axis_a.set_title("(a) Total emissions", pad=7)
    axis_a.legend(frameon=False, fontsize=8, loc="upper left")

    axis_b.semilogy(x, intensity, marker="o", linewidth=1.5, markersize=4.2, color=green)
    axis_b.set_ylim(intensity.min() * 0.72, intensity.max() * 1.28)
    annotate_series(axis_b, x, intensity, compact_value, green, 7)
    axis_b.set_ylabel(r"kg CO$_2$e per recovered short ton")
    axis_b.set_title("(b) Emissions intensity", pad=7)

    axis_c.plot(x, thresholds, marker="o", linewidth=1.5, markersize=4.2, color=blue)
    axis_c.set_ylabel("Critical residual-capacity factor")
    axis_c.set_ylim(0, max(thresholds) * 1.12)
    threshold_offsets = [7 if index % 2 == 0 else 14 for index in range(len(x))]
    annotate_series(axis_c, x, thresholds, lambda value: f"{value:.3f}", blue, threshold_offsets, fontsize=5.3)
    axis_c.set_title("(c) Capacity threshold", pad=7)

    axis_d.plot(x, paths, marker="o", linewidth=1.4, markersize=4.0, color=grey, label="Paths")
    axis_d.plot(x, scenarios, marker="s", linewidth=1.4, markersize=3.8, color=orange, label="Scenarios")
    annotate_series(axis_d, x, paths, lambda value: f"{value:.0f}", grey, 7)
    annotate_series(axis_d, x, scenarios, lambda value: f"{value:.0f}", orange, -8)
    axis_d.set_ylabel("Count")
    axis_d.set_title("(d) Episode and scenario size", pad=7)
    axis_d.legend(frameon=False, fontsize=8, loc="upper left")

    for axis in axes.ravel():
        axis.set_xticks(x, month_labels)
        axis.set_xlabel("2025 month")
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.55)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=8.5)
        axis.xaxis.label.set_size(8.5)
        axis.yaxis.label.set_size(8.5)
        axis.title.set_size(9.5)

    save_figure(fig, output_dir, "full_year_validation")

    runtime_fig, runtime_axis = plt.subplots(figsize=(6.3, 3.0))
    runtime_axis.semilogy(x, extensive_time, marker="o", linewidth=1.5, markersize=4.2, color=blue, label="Extensive form")
    runtime_axis.semilogy(x, benders_time, marker="s", linewidth=1.5, markersize=4.0, color=orange, label="Benders decomposition")
    annotate_series(runtime_axis, x, extensive_time, lambda value: f"{value:.2f}", blue, 7, fontsize=5.6)
    annotate_series(runtime_axis, x, benders_time, lambda value: f"{value:.2f}", orange, -8, fontsize=5.6)
    runtime_axis.set_xticks(x, month_labels)
    runtime_axis.set_xlabel("2025 month")
    runtime_axis.set_ylabel("Elapsed solution time (s)")
    runtime_axis.set_title("Algorithm solution time across monthly episodes", pad=8)
    runtime_axis.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    runtime_axis.spines["top"].set_visible(False)
    runtime_axis.spines["right"].set_visible(False)
    runtime_axis.tick_params(labelsize=8.5)
    runtime_axis.xaxis.label.set_size(8.5)
    runtime_axis.yaxis.label.set_size(8.5)
    runtime_axis.title.set_size(10)
    runtime_axis.legend(frameon=False, fontsize=8.5, loc="upper left")
    save_figure(runtime_fig, output_dir, "full_year_algorithm_time")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = load_rows(args.input)
    if len(rows) < 2:
        raise ValueError("The full-year figure requires at least two completed episodes")
    if any(row.get("usable", "False") != "True" for row in rows):
        raise ValueError("The figure input contains an unusable episode")
    plot_full_year(rows, args.output_dir)
    print(f"Wrote full-year figures to {args.output_dir}")


if __name__ == "__main__":
    main()
