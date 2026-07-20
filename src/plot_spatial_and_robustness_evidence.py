"""Create information-dense spatial and robustness figures from saved results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUTPUT = RESULTS / "trd_figure_evidence"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_events(smoke: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(RESULTS / "trd_time_expanded_recovery" / "full_year_events.csv")
    if smoke:
        events = events.loc[events["month"].eq(1)].copy()
    airports = pd.read_csv(
        ROOT / "data" / "reference" / "ourairports_airports.csv",
        usecols=["iata_code", "latitude_deg", "longitude_deg"],
    ).dropna(subset=["iata_code"])
    airports = airports.drop_duplicates("iata_code")
    return events, airports


def draw_network(ax, routes: pd.DataFrame, airports: pd.DataFrame, limits: tuple[float, float, float, float], top_labels: int) -> None:
    lon_min, lon_max, lat_min, lat_max = limits
    selected = routes[
        routes["origin_lon"].between(lon_min, lon_max)
        & routes["dest_lon"].between(lon_min, lon_max)
        & routes["origin_lat"].between(lat_min, lat_max)
        & routes["dest_lat"].between(lat_min, lat_max)
    ].nlargest(80, "exposure")
    maximum = max(float(selected["exposure"].max()), 1e-9)
    for row in selected.itertuples(index=False):
        width = 0.25 + 1.8 * np.sqrt(row.exposure / maximum)
        ax.plot(
            [row.origin_lon, row.dest_lon],
            [row.origin_lat, row.dest_lat],
            color="#5b6b7a",
            linewidth=width,
            alpha=0.20,
            zorder=1,
        )
    points = airports[
        airports["longitude_deg"].between(lon_min, lon_max)
        & airports["latitude_deg"].between(lat_min, lat_max)
    ]
    ax.scatter(points["longitude_deg"], points["latitude_deg"], s=5, color="#b9c0c7", alpha=0.45, zorder=2)
    exposure = routes.groupby(["ORIGIN", "origin_lat", "origin_lon"], as_index=False)["exposure"].sum()
    exposure = exposure[
        exposure["origin_lon"].between(lon_min, lon_max)
        & exposure["origin_lat"].between(lat_min, lat_max)
    ]
    size = 10 + 140 * np.sqrt(exposure["exposure"] / exposure["exposure"].max())
    ax.scatter(
        exposure["origin_lon"],
        exposure["origin_lat"],
        s=size,
        color="#b43c3c",
        edgecolor="white",
        linewidth=0.35,
        alpha=0.80,
        zorder=3,
    )
    label_offsets = {
        "EWR": (5, 7, "left"),
        "JFK": (7, -8, "left"),
        "PHL": (-12, -7, "right"),
    }
    for row in exposure.nlargest(top_labels, "exposure").itertuples(index=False):
        dx, dy, ha = label_offsets.get(row.ORIGIN, (2, 2, "left"))
        ax.annotate(
            row.ORIGIN,
            (row.origin_lon, row.origin_lat),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=6.3,
            zorder=4,
        )
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.grid(color="#d9dde1", linewidth=0.35, alpha=0.65)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    for spine in ax.spines.values():
        spine.set_color("#9ca3af")
        spine.set_linewidth(0.5)


def spatial_figure(smoke: bool) -> None:
    events, airport_lookup = load_events(smoke)
    route = (
        events.groupby(["ORIGIN", "DEST"], as_index=False)
        .agg(exposure=("demand_short_tons", "sum"), cancellations=("event_id", "size"), distance=("air_distance_miles", "median"))
        .merge(airport_lookup.add_prefix("origin_"), left_on="ORIGIN", right_on="origin_iata_code", how="left")
        .merge(airport_lookup.add_prefix("dest_"), left_on="DEST", right_on="dest_iata_code", how="left")
        .rename(
            columns={
                "origin_latitude_deg": "origin_lat",
                "origin_longitude_deg": "origin_lon",
                "dest_latitude_deg": "dest_lat",
                "dest_longitude_deg": "dest_lon",
            }
        )
        .dropna(subset=["origin_lat", "origin_lon", "dest_lat", "dest_lon"])
    )
    origin = events.groupby("ORIGIN", as_index=False).agg(exposure=("demand_short_tons", "sum"), cancellations=("event_id", "size"))
    origin = origin.sort_values("exposure", ascending=False).reset_index(drop=True)
    origin["rank"] = np.arange(1, len(origin) + 1)
    origin["cumulative_exposure_share"] = origin["exposure"].cumsum() / origin["exposure"].sum()

    bins = [0, 500, 1000, 1500, 2000, np.inf]
    labels = ["<500", "500--999", "1,000--1,499", "1,500--1,999", "2,000+"]
    events = events.assign(distance_band=pd.cut(events["air_distance_miles"], bins=bins, labels=labels, right=False))
    distance = events.groupby("distance_band", observed=True).agg(exposure=("demand_short_tons", "sum"), cancellations=("event_id", "size")).reindex(labels)
    distance["exposure_share"] = distance["exposure"] / distance["exposure"].sum()
    distance["cancellation_share"] = distance["cancellations"] / distance["cancellations"].sum()

    style()
    fig = plt.figure(figsize=(7.20, 5.35))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.82], hspace=0.34, wspace=0.30)
    ax_map = fig.add_subplot(grid[0, :])
    draw_network(ax_map, route, airport_lookup, (-125, -66, 24, 50), 12)
    ax_map.set_title("(a) Contiguous U.S. cancellation-exposure network", loc="left", weight="bold")
    ax_map.text(
        0.995,
        0.98,
        "Bubble area: origin exposure | Lines: 80 highest-exposure routes",
        transform=ax_map.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color="#4b5563",
    )

    ax_curve = fig.add_subplot(grid[1, 0])
    ax_curve.plot(origin["rank"], 100 * origin["cumulative_exposure_share"], color="#274c77", linewidth=1.8)
    ax_curve.fill_between(origin["rank"], 0, 100 * origin["cumulative_exposure_share"], color="#d8e3ef", alpha=0.65)
    for count in (10, 25):
        if len(origin) >= count:
            value = 100 * origin.loc[count - 1, "cumulative_exposure_share"]
            ax_curve.scatter([count], [value], color="#b43c3c", s=22, zorder=3)
            ax_curve.annotate(f"Top {count}: {value:.1f}%", (count, value), xytext=(6, -2), textcoords="offset points", fontsize=6.8)
    ax_curve.set_xlim(1, len(origin))
    ax_curve.set_ylim(0, 102)
    ax_curve.set_xlabel("Origin airports ranked by expected exposure")
    ax_curve.set_ylabel("Cumulative exposure (%)")
    ax_curve.set_title("(b) Origin-airport concentration", loc="left", weight="bold")
    ax_curve.grid(alpha=0.25)

    ax_distance = fig.add_subplot(grid[1, 1])
    x = np.arange(len(distance))
    width = 0.32
    ax_distance.bar(x - width / 2, 100 * distance["cancellation_share"], width, label="Cancellations", color="#9ca3af")
    ax_distance.bar(x + width / 2, 100 * distance["exposure_share"], width, label="Expected exposure", color="#274c77")
    for idx, value in enumerate(100 * distance["cancellation_share"]):
        ax_distance.text(idx - width / 2, value + 0.9, f"{value:.1f}", ha="center", va="bottom", fontsize=5.7)
    for idx, value in enumerate(100 * distance["exposure_share"]):
        ax_distance.text(idx + width / 2, value + 0.9, f"{value:.1f}", ha="center", va="bottom", fontsize=5.7)
    ax_distance.set_xticks(x, labels, rotation=20, ha="right")
    ax_distance.set_ylabel("Annual share (%)")
    ax_distance.set_xlabel("Scheduled distance (miles)")
    ax_distance.set_title("(c) Distance structure", loc="left", weight="bold")
    ax_distance.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.34), borderaxespad=0.0)
    y_limit = max(float(100 * distance["cancellation_share"].max()), float(100 * distance["exposure_share"].max())) + 8.0
    ax_distance.set_ylim(0, y_limit)
    ax_distance.margins(x=0.08)
    ax_distance.grid(axis="y", alpha=0.25)

    suffix = "_smoke" if smoke else ""
    FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"fig_spatial_exposure_structure{suffix}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"fig_spatial_exposure_structure{suffix}.png", dpi=260, bbox_inches="tight")
    origin.to_csv(OUTPUT / f"origin_exposure_concentration{suffix}.csv", index=False)
    distance.reset_index(names="distance_band").to_csv(OUTPUT / f"distance_structure{suffix}.csv", index=False)
    plt.close(fig)


def robustness_rows() -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    primary = pd.read_csv(RESULTS / "primary_summary" / "timeaware_monthly.csv")
    central = primary.loc[primary["comparison"].eq("coordinated_multimodal")].sort_values("month")
    capacity = pd.read_csv(RESULTS / "trd_time_expanded_recovery" / "capacity_sensitivity_monthly.csv")
    capacity = capacity.loc[np.isclose(capacity["residual_capacity_fraction"], 0.25)].sort_values("month")
    delays = pd.read_csv(RESULTS / "trd_execution_conditioned_audit" / "full_year_20260713_monthly.csv").sort_values("month")
    stress = pd.read_csv(RESULTS / "trd_joint_stress_audit" / "full_year_20260714_monthly.csv").sort_values("month")
    stress_wape = pd.read_csv(RESULTS / "trd_joint_stress_audit" / "demand140_full_20260716_monthly.csv").sort_values("month")
    observed = pd.read_csv(RESULTS / "trd_observed_network_audit" / "full_year_20260714_monthly.csv")

    labels = [
        "Central planning case",
        "25% residual capacity",
        "Observed arrival delays",
        "120% demand + 25% capacity + delays",
        "140% demand + 25% capacity + delays",
        "Current-month lane demand",
        "Current-month demand + delays",
        "Restrictive ground geometry",
        "Joint observed operating envelope",
    ]
    values = [
        central["maximum_recovery_rate"].to_numpy(float),
        capacity["maximum_recovery_rate"].to_numpy(float),
        delays["execution_conditioned_maximum_recovery_rate"].to_numpy(float),
        stress["maximum_recovery_rate"].to_numpy(float),
        stress_wape["maximum_recovery_rate"].to_numpy(float),
    ]
    weights = [
        central["demand_short_tons"].to_numpy(float),
        capacity["demand_short_tons"].to_numpy(float),
        delays["demand_short_tons"].to_numpy(float),
        stress["demand_short_tons"].to_numpy(float),
        stress_wape["demand_short_tons"].to_numpy(float),
    ]
    for case in (
        "current_lane_demand",
        "current_lane_demand_with_observed_delays",
        "restrictive_ground_geometry",
        "joint_observed_operational_envelope",
    ):
        subset = observed.loc[observed["case"].eq(case)].sort_values("month")
        values.append(subset["maximum_recovery_rate"].to_numpy(float))
        weights.append(subset["demand_short_tons"].to_numpy(float))
    return labels, values, weights


def robustness_figure(smoke: bool) -> None:
    labels, values, weights = robustness_rows()
    if smoke:
        values = [row[:3] for row in values]
        weights = [row[:3] for row in weights]
        month_labels = MONTH_LABELS[:3]
    else:
        month_labels = MONTH_LABELS
    matrix = np.vstack(values)
    annual = np.array([np.average(row, weights=weight) for row, weight in zip(values, weights)])
    minimum = matrix.min(axis=1)
    display = np.column_stack([matrix, annual, minimum]) * 100
    columns = month_labels + ["Weighted", "Minimum"]

    style()
    cmap = LinearSegmentedColormap.from_list("recovery", ["#b43c3c", "#f2d096", "#dbe9df", "#2f6b4f"])
    width = 8.5
    fig, ax = plt.subplots(figsize=(width, 5.0), constrained_layout=False)
    fig.subplots_adjust(left=0.30, right=0.88, bottom=0.27, top=0.90)
    image = ax.imshow(display, aspect="auto", cmap=cmap, vmin=80, vmax=100)
    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            value = display[row, column]
            color = "white" if value < 84 or value > 97 else "#111827"
            weight = "bold" if column >= len(month_labels) else "normal"
            ax.text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=6.5, color=color, weight=weight)
    ax.set_xticks(np.arange(len(columns)), columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.axvline(len(month_labels) - 0.5, color="white", linewidth=2.2)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Maximum recovery (%)")
    suffix = "_smoke" if smoke else ""
    FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"fig_robustness_matrix{suffix}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"fig_robustness_matrix{suffix}.png", dpi=260, bbox_inches="tight")
    pd.DataFrame(display, index=labels, columns=columns).to_csv(OUTPUT / f"robustness_matrix{suffix}.csv")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot spatial and robustness evidence from saved results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    spatial_figure(args.smoke)
    robustness_figure(args.smoke)
    print(f"Created spatial and robustness figures (smoke={args.smoke}).")


if __name__ == "__main__":
    main()
