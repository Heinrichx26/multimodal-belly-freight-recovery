"""Plot saved robust service-envelope audit results without solving models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "omega_synthetic" / "service_envelope_2025.csv"
DEFAULT_OUTPUT = ROOT / "figures" / "service_envelope_profiles"


def read_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows: list[dict[str, object]] = []
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "family": row["family"],
                    "demand_count": int(row["demand_count"]),
                    "profile": tuple(json.loads(row["profile"])),
                }
            )
    if not rows:
        raise ValueError(f"No service-envelope rows found in {path}")
    return rows


def annotate_profile(axis: plt.Axes, profile: tuple[float, ...], demand_count: int) -> None:
    """Add compact point values while keeping the two series legible at zero."""
    offset = 8 if demand_count == 4 else -10
    vertical_alignment = "bottom" if offset > 0 else "top"
    for x_value, value in enumerate(profile):
        if x_value == 0 and demand_count == 8 and abs(value) < 1e-12:
            continue
        axis.annotate(
            f"{value:.2f}",
            xy=(x_value, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=6.2,
            color="#222222",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )


def plot(rows: list[dict[str, object]], output_stem: Path) -> None:
    family_order = ("hub-and-spoke", "grid", "transfer-rich")
    labels = {
        "hub-and-spoke": "Hub-and-spoke",
        "grid": "Grid",
        "transfer-rich": "Transfer-rich",
    }
    colors = {4: "#1f4e79", 8: "#b45f06"}
    markers = {4: "o", 8: "s"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), sharey=True)
    for axis, family in zip(axes, family_order):
        family_rows = [row for row in rows if row["family"] == family]
        for row in sorted(family_rows, key=lambda item: int(item["demand_count"])):
            demand_count = int(row["demand_count"])
            profile = row["profile"]
            axis.plot(
                range(len(profile)),
                profile,
                marker=markers[demand_count],
                linewidth=1.5,
                markersize=4,
                color=colors[demand_count],
                label=f"{demand_count} demands",
            )
            annotate_profile(axis, profile, demand_count)
        axis.set_title(labels[family], fontsize=9)
        axis.set_xlabel("Resource units", fontsize=8)
        axis.set_xticks((0, 1, 2, 3))
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", linewidth=0.35, alpha=0.45)
        axis.set_ylim(-0.06, 1.02)
        axis.set_xlim(-0.16, 3.16)
    axes[0].set_ylabel("Guaranteed recovery share", fontsize=8)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(pad=0.6)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plot(read_rows(args.input), args.output)
    print(
        f"Wrote {args.output}.pdf, {args.output}.svg, and {args.output}.png",
        flush=True,
    )


if __name__ == "__main__":
    main()
