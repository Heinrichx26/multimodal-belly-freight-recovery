from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(ROOT / "results" / "primary_summary" / "timeaware_annual_summary.csv")
summary["label"] = summary["comparison"].str.replace("_", " ").str.title()
order = ["coordinated_air", "coordinated_multimodal", "coordinated_multimodal_no_alternate", "same_carrier_air", "same_carrier_multimodal"]
summary["order"] = summary["comparison"].map({x: i for i, x in enumerate(order)})
summary = summary.loc[summary["comparison"].isin(order)].sort_values("order")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), constrained_layout=True)
colors = ["#6b7280", "#111827", "#2563eb", "#9ca3af", "#b91c1c"]
x = summary["weighted_maximum_recovery"] * 100
y = summary["intensity"]
axes[0].scatter(x, y, s=52, c=colors, edgecolor="white", linewidth=.7, zorder=3)
label_specs = {
    "coordinated_air": ((-8, -14), "right"),
    "coordinated_multimodal": ((8, -14), "right"),
    "coordinated_multimodal_no_alternate": ((8, 9), "right"),
    "same_carrier_air": ((6, 6), "left"),
    "same_carrier_multimodal": ((6, -14), "left"),
}
for xi, yi, label, key in zip(x, y, summary["label"], summary["comparison"]):
    short = label.replace("Coordinated Multimodal No Alternate", "No alternate airport").replace("Same Carrier", "Same-carrier")
    if "Coordinated Multimodal" in short and "No alternate" not in short:
        short = "Coordinated multimodal"
    elif short == "Coordinated Air":
        short = "Coordinated air"
    offset, alignment = label_specs[key]
    axes[0].annotate(
        short,
        (xi, yi),
        xytext=offset,
        textcoords="offset points",
        fontsize=7,
        ha=alignment,
        annotation_clip=True,
    )
axes[0].set_xlabel("Maximum recovery rate (%)")
axes[0].set_ylabel("Recovery emissions (kg CO$_2$e/short ton)")
axes[0].set_title("(a) Recovery--emissions frontier", loc="left", fontsize=9, weight="bold")
axes[0].set_xlim(84.5, 100.0)
axes[0].set_ylim(202, 263)
axes[0].grid(alpha=.2)

capacity = pd.read_csv(ROOT / "results" / "trd_time_expanded_recovery" / "capacity_sensitivity_summary.csv")
capacity["target_feasible_months"] = capacity["target_feasible_months"].astype(float)
central_intensity = float(
    summary.loc[
        summary["comparison"].eq("coordinated_multimodal"),
        "intensity",
    ].iloc[0]
)
central_recovery = float(
    summary.loc[
        summary["comparison"].eq("coordinated_multimodal"),
        "weighted_maximum_recovery",
    ].iloc[0]
)
capacity.loc[capacity["residual_capacity_fraction"].eq(0.50), "kgco2e_per_recovered_short_ton"] = central_intensity
capacity.loc[capacity["residual_capacity_fraction"].eq(0.50), "maximum_recovery_rate"] = central_recovery
cap = capacity.assign(
    **{
        "Residual capacity (%)": capacity["residual_capacity_fraction"] * 100,
        "Maximum recovery (%)": capacity["maximum_recovery_rate"] * 100,
        "Emissions": capacity["kgco2e_per_recovered_short_ton"],
    }
)
ax2 = axes[1]
ax2.plot(cap["Residual capacity (%)"], cap["Maximum recovery (%)"], marker="o", color="#2563eb", label="Maximum recovery")
ax2.set_xlabel("Residual belly capacity (%)")
ax2.set_ylabel("Maximum recovery (%)", color="#2563eb")
ax2.tick_params(axis="y", labelcolor="#2563eb")
ax2.set_ylim(92.8, 94.6)
ax2.grid(alpha=.2)
ax3 = ax2.twinx()
ax3.plot(cap["Residual capacity (%)"], cap["Emissions"], marker="s", color="#b91c1c", label="Unit emissions")
ax3.set_ylabel("kg CO$_2$e/short ton", color="#b91c1c")
ax3.tick_params(axis="y", labelcolor="#b91c1c")
ax3.set_ylim(207.5, 213)
ax2.set_title("(b) Capacity sensitivity", loc="left", fontsize=9, weight="bold")
fig.savefig(OUT / "fig_recovery_frontier_mechanisms.pdf", bbox_inches="tight")
plt.close(fig)

latest_paths = sorted(
    (ROOT / "results" / "trd_main_method").glob(
        "full_timeaware_20260716_month_*.csv"
    )
)
latest_monthly = pd.concat(
    [pd.read_csv(path) for path in latest_paths],
    ignore_index=True,
)
latest_monthly = latest_monthly[
    latest_monthly["variant"].isin(
        ["same_carrier_air", "coordinated_air", "coordinated_multimodal"]
    )
].copy()
latest_monthly["target_feasible"] = (
    latest_monthly["target_feasible"].astype(str).str.lower().eq("true")
)
latest_annual = (
    latest_monthly.groupby("variant", as_index=False)
    .agg(
        maximum_recoverable_short_tons=(
            "maximum_recoverable_short_tons",
            "sum",
        ),
        demand_short_tons=("demand_short_tons", "sum"),
        target_feasible_months=("target_feasible", "sum"),
        recovered_short_tons=("recovered_short_tons", "sum"),
        recovery_kgco2e=("recovery_kgco2e", "sum"),
        direct_belly_short_tons=("direct_belly_short_tons", "sum"),
        direct_road_short_tons=("direct_road_short_tons", "sum"),
        destination_air_ground_short_tons=(
            "destination_air_ground_short_tons",
            "sum",
        ),
        origin_ground_air_short_tons=("origin_ground_air_short_tons", "sum"),
    )
    .rename(columns={"variant": "regime"})
)
latest_annual["maximum_recovery_rate"] = (
    latest_annual["maximum_recoverable_short_tons"]
    / latest_annual["demand_short_tons"]
)
latest_annual["kgco2e_per_recovered_short_ton"] = (
    latest_annual["recovery_kgco2e"] / latest_annual["recovered_short_tons"]
)
latest_annual["deadline_hours"] = 24
latest_annual["recovery_target"] = 0.80

annual = pd.read_csv(ROOT / "results" / "trd_time_expanded_recovery" / "full_year_scenario_summary.csv")
annual = annual[
    ~(
        annual["deadline_hours"].eq(24)
        & annual["recovery_target"].eq(0.80)
        & annual["regime"].isin(latest_annual["regime"])
    )
]
annual = pd.concat([latest_annual, annual], ignore_index=True, sort=False)
regimes = ["same_carrier_air", "coordinated_air", "coordinated_multimodal"]
regime_labels = ["Same-carrier air", "Coordinated air", "Coordinated multimodal"]
regime_colors = ["#9ca3af", "#2563eb", "#111827"]
settings = [(24, 0.80, "24 h / 80%"), (48, 0.95, "48 h / 95%")]

fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.0), constrained_layout=True)
positions = range(len(settings))
bar_width = 0.23
for j, (regime, label, color) in enumerate(zip(regimes, regime_labels, regime_colors)):
    rows = []
    for deadline, target, _ in settings:
        row = annual[
            annual["deadline_hours"].eq(deadline)
            & annual["recovery_target"].eq(target)
            & annual["regime"].eq(regime)
        ].iloc[0]
        rows.append(row)
    offset = (j - 1) * bar_width
    recovery = [100 * row["maximum_recovery_rate"] for row in rows]
    feasible = [row["target_feasible_months"] for row in rows]
    axes[0].bar([x + offset for x in positions], recovery, width=bar_width, color=color, label=label)
    axes[1].bar([x + offset for x in positions], feasible, width=bar_width, color=color, label=label)
    for x, value in zip([x + offset for x in positions], recovery):
        axes[0].text(x, value + .25, f"{value:.1f}", ha="center", va="bottom", fontsize=6.5)
    for x, value in zip([x + offset for x in positions], feasible):
        axes[1].text(x, value + .15, f"{int(value)}/12", ha="center", va="bottom", fontsize=6.5)

setting_labels = [label for _, _, label in settings]
axes[0].set_xticks(list(positions), setting_labels)
axes[0].set_ylim(80, 102)
axes[0].set_ylabel("Maximum recovery (%)")
axes[0].set_title("(a) Recovery capability", loc="left", fontsize=9, weight="bold")
axes[0].legend(ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.20), borderaxespad=0.0)
axes[0].grid(axis="y", alpha=.2)

axes[1].set_xticks(list(positions), setting_labels)
axes[1].set_ylim(0, 13.4)
axes[1].set_ylabel("Target-feasible months")
axes[1].set_title("(b) Reliability of target attainment", loc="left", fontsize=9, weight="bold")
axes[1].grid(axis="y", alpha=.2)

components = [
    ("direct_belly_short_tons", "Direct belly", "#374151"),
    ("destination_air_ground_short_tons", "Destination transfer", "#2563eb"),
    ("origin_ground_air_short_tons", "Origin transfer", "#60a5fa"),
    ("direct_road_short_tons", "Direct road", "#b91c1c"),
]
multimodal_rows = []
for deadline, target, _ in settings:
    multimodal_rows.append(
        annual[
            annual["deadline_hours"].eq(deadline)
            & annual["recovery_target"].eq(target)
            & annual["regime"].eq("coordinated_multimodal")
        ].iloc[0]
    )
bottom = [0.0, 0.0]
for column, label, color in components:
    shares = [100 * row[column] / row["recovered_short_tons"] for row in multimodal_rows]
    axes[2].bar(list(positions), shares, bottom=bottom, width=.52, color=color, label=label)
    bottom = [a + b for a, b in zip(bottom, shares)]
for x, row in zip(positions, multimodal_rows):
    axes[2].text(
        x,
        42,
        f"{row['kgco2e_per_recovered_short_ton']:.2f}\nkg CO$_2$e/short ton",
        color="white",
        ha="center",
        va="center",
        fontsize=7,
        weight="bold",
    )
axes[2].set_xticks(list(positions), setting_labels)
axes[2].set_ylim(0, 102)
axes[2].set_ylabel("Recovered cargo share (%)")
axes[2].set_title("(c) Coordinated multimodal path composition and carbon intensity", loc="left", fontsize=9, weight="bold")
axes[2].legend(ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16))
axes[2].grid(axis="y", alpha=.2)

fig.savefig(OUT / "fig_deadline_carbon_tradeoff.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_deadline_carbon_tradeoff.png", dpi=220, bbox_inches="tight")
plt.close(fig)
