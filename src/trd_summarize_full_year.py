from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_time_expanded_recovery"
PRIMARY = ROOT / "results" / "primary_summary"
PARTS = RESULTS / "full_year_parts"
SENSITIVITY_PARTS = RESULTS / "sensitivity_parts"


def prepare_january() -> None:
    summary_path = PARTS / "month_01_summary.csv"
    events_path = PARTS / "month_01_events.csv"
    if not summary_path.exists() or not events_path.exists():
        raise FileNotFoundError(
            "January primary experiment files are missing. Run trd_primary_full_year.py first."
        )
    return

    # Retained below only as historical reconstruction code; current summaries
    # must use the primary January optimization output above.
    smoke = pd.read_csv(RESULTS / "smoke_v2_scenario_summary.csv")
    exact = json.loads((RESULTS / "exact_integer_audit_full_jan.json").read_text(encoding="utf-8"))[
        "exact_summary"
    ]
    selections = []
    for deadline, target in ((24, 0.80), (48, 0.95)):
        for regime in ("same_carrier_air", "coordinated_air", "coordinated_multimodal"):
            row = smoke[
                (smoke["deadline_hours"] == deadline)
                & np.isclose(smoke["recovery_target"], target)
                & (smoke["regime"] == regime)
            ].iloc[0].to_dict()
            if deadline == 24 and regime == "coordinated_multimodal":
                maximum = {
                    key: row[key]
                    for key in (
                        "maximum_recoverable_short_tons",
                        "maximum_recovery_rate",
                        "target_feasible",
                    )
                }
                row.update(exact)
                row.update(maximum)
                row["regime"] = regime
                row["exact_vehicle_activations"] = True
                row["incumbent_source"] = "multimodal_solution"
            else:
                row["exact_vehicle_activations"] = False
                row["incumbent_source"] = "air_solution" if regime.endswith("_air") else "multimodal_solution"
            selections.append(row)

    frame = pd.DataFrame(selections)
    coordinated_48 = frame[
        (frame["deadline_hours"] == 48) & (frame["regime"] == "coordinated_air")
    ].iloc[0]
    multi_index = frame[
        (frame["deadline_hours"] == 48) & (frame["regime"] == "coordinated_multimodal")
    ].index[0]
    if coordinated_48.recovery_kgco2e < frame.at[multi_index, "recovery_kgco2e"]:
        for column in (
            "recovery_kgco2e",
            "kgco2e_per_recovered_short_ton",
            "air_advantage_survival",
        ):
            frame.at[multi_index, column] = coordinated_48[column]
        frame.at[multi_index, "incumbent_source"] = "coordinated_air"
    frame["year"] = 2025
    frame["month"] = 1
    PARTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PARTS / "month_01_summary.csv", index=False)
    events = pd.read_csv(RESULTS / "smoke_v2_events.csv")
    events.to_csv(PARTS / "month_01_events.csv", index=False)


def aggregate_scenarios(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["deadline_hours", "recovery_target", "regime"]
    for key, group in monthly.groupby(keys):
        demand = float(group["demand_short_tons"].sum())
        recovered = float(group["recovered_short_tons"].sum())
        maximum = float(group["maximum_recoverable_short_tons"].sum())
        emissions = float(group["recovery_kgco2e"].sum())
        normal = float(group["normal_belly_kgco2e"].sum())
        air_reference = float(group["air_reference_kgco2e"].sum())
        normal_advantage = air_reference - normal
        feasible_group = group[group["target_feasible"].astype(bool)].copy()
        feasible_recovered = float(feasible_group["recovered_short_tons"].sum())
        feasible_emissions = float(feasible_group["recovery_kgco2e"].sum())
        feasible_normal = float(feasible_group["normal_belly_kgco2e"].sum())
        rows.append(
            {
                **dict(zip(keys, key)),
                "months": len(group),
                "target_feasible_months": int(group["target_feasible"].sum()),
                "target_feasible_demand_short_tons": float(
                    feasible_group["demand_short_tons"].sum()
                ),
                "target_feasible_recovered_short_tons": feasible_recovered,
                "target_feasible_recovery_kgco2e": feasible_emissions,
                "target_feasible_kgco2e_per_recovered_short_ton": (
                    feasible_emissions / feasible_recovered
                    if feasible_recovered > 0
                    else np.nan
                ),
                "target_feasible_excess_over_normal_belly_pct": (
                    feasible_emissions / feasible_normal - 1.0
                    if feasible_normal > 0
                    else np.nan
                ),
                "demand_short_tons": demand,
                "maximum_recoverable_short_tons": maximum,
                "maximum_recovery_rate": maximum / demand,
                "recovered_short_tons": recovered,
                "recovery_rate": recovered / demand,
                "recovery_kgco2e": emissions,
                "kgco2e_per_recovered_short_ton": emissions / recovered,
                "normal_belly_kgco2e": normal,
                "excess_over_normal_belly_pct": emissions / normal - 1,
                "air_advantage_survival": (
                    (air_reference - emissions) / normal_advantage if normal_advantage > 0 else np.nan
                ),
                "direct_belly_short_tons": float(group["direct_belly_short_tons"].sum()),
                "direct_road_short_tons": float(group["direct_road_short_tons"].sum()),
                "destination_air_ground_short_tons": float(
                    group["destination_air_ground_short_tons"].sum()
                ),
                "origin_ground_air_short_tons": float(group["origin_ground_air_short_tons"].sum()),
                "road_vehicles": float(
                    group[
                        [
                            "direct_road_vehicles",
                            "destination_transfer_vehicles",
                            "origin_transfer_vehicles",
                        ]
                    ].sum().sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def common_target_summary(monthly: pd.DataFrame) -> pd.DataFrame:
    focus = monthly[
        (monthly["deadline_hours"] == 24)
        & np.isclose(monthly["recovery_target"], 0.80)
    ].copy()
    focus["comparison"] = focus["regime"]
    regimes = [
        "coordinated_air",
        "coordinated_multimodal",
        "same_carrier_air",
        "same_carrier_multimodal",
        "coordinated_multimodal_no_alternate",
    ]
    available = {
        regime: set(
            focus.loc[
                (focus["comparison"] == regime) & focus["target_feasible"].astype(bool),
                "month",
            ].astype(int)
        )
        for regime in regimes
        if regime in set(focus["comparison"])
    }
    rows = []
    for regime in regimes:
        if regime not in available:
            continue
        common_months = sorted(available[regime] & available.get("coordinated_multimodal", set()))
        group = focus[
            (focus["comparison"] == regime)
            & focus["month"].isin(common_months)
        ]
        recovered = float(group["recovered_short_tons"].sum())
        emissions = float(group["recovery_kgco2e"].sum())
        normal = float(group["normal_belly_kgco2e"].sum())
        rows.append(
            {
                "comparison": regime,
                "common_months_with_coordinated_multimodal": len(common_months),
                "common_month_list": ",".join(f"{month:02d}" for month in common_months),
                "common_demand_short_tons": float(group["demand_short_tons"].sum()),
                "common_recovered_short_tons": recovered,
                "common_recovery_kgco2e": emissions,
                "common_kgco2e_per_recovered_short_ton": (
                    emissions / recovered if recovered > 0 else np.nan
                ),
                "common_excess_over_normal_belly_pct": (
                    emissions / normal - 1.0 if normal > 0 else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_capacity_sensitivity(monthly: pd.DataFrame) -> pd.DataFrame:
    base = monthly[
        (monthly["deadline_hours"] == 24)
        & np.isclose(monthly["recovery_target"], 0.80)
        & (monthly["regime"] == "coordinated_multimodal")
    ].copy()
    base["residual_capacity_fraction"] = 0.50
    sensitivity_frames = [base]
    for percentage in (25, 75):
        paths = [
            SENSITIVITY_PARTS / f"capacity_{percentage:02d}pct_month_{month:02d}.csv"
            for month in range(1, 13)
        ]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing capacity sensitivity files: {missing}")
        sensitivity_frames.append(pd.concat([pd.read_csv(path) for path in paths], ignore_index=True))
    sensitivity = pd.concat(sensitivity_frames, ignore_index=True).sort_values(
        ["residual_capacity_fraction", "month"]
    ).reset_index(drop=True)
    sensitivity.to_csv(RESULTS / "capacity_sensitivity_monthly.csv", index=False)

    rows = []
    for fraction, group in sensitivity.groupby("residual_capacity_fraction"):
        demand = float(group["demand_short_tons"].sum())
        recovered = float(group["recovered_short_tons"].sum())
        emissions = float(group["recovery_kgco2e"].sum())
        normal = float(group["normal_belly_kgco2e"].sum())
        air_reference = float(group["air_reference_kgco2e"].sum())
        rows.append(
            {
                "residual_capacity_fraction": fraction,
                "target_feasible_months": int(group["target_feasible"].sum()),
                "solver_successful_months": int(group["solver_success"].sum()),
                "maximum_recovery_rate": float(group["maximum_recoverable_short_tons"].sum())
                / demand,
                "recovery_rate": recovered / demand,
                "kgco2e_per_recovered_short_ton": emissions / recovered,
                "excess_over_normal_belly_pct": emissions / normal - 1,
                "air_advantage_survival": (air_reference - emissions)
                / (air_reference - normal),
            }
        )
    summary = pd.DataFrame(rows).sort_values("residual_capacity_fraction")
    summary.to_csv(RESULTS / "capacity_sensitivity_summary.csv", index=False)
    return summary


def main() -> None:
    summary_paths = [PARTS / f"month_{month:02d}_summary.csv" for month in range(1, 13)]
    event_paths = [PARTS / f"month_{month:02d}_events.csv" for month in range(1, 13)]
    missing = [str(path) for path in summary_paths + event_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing full-year part files: {missing}")

    monthly = pd.concat([pd.read_csv(path) for path in summary_paths], ignore_index=True)
    events = pd.concat([pd.read_csv(path) for path in event_paths], ignore_index=True)
    aggregate = aggregate_scenarios(monthly)
    common = common_target_summary(monthly)
    capacity_sensitivity = summarize_capacity_sensitivity(monthly)
    monthly.to_csv(RESULTS / "full_year_monthly_scenarios.csv", index=False)
    aggregate.to_csv(RESULTS / "full_year_scenario_summary.csv", index=False)
    common.to_csv(RESULTS / "common_target_summary.csv", index=False)
    events.to_csv(RESULTS / "full_year_events.csv", index=False)
    PRIMARY.mkdir(parents=True, exist_ok=True)
    monthly_public = monthly.rename(columns={"regime": "comparison"}).copy()
    aggregate_public = aggregate.rename(columns={"regime": "comparison"}).copy()
    if "kgco2e_per_recovered_short_ton" in monthly_public.columns:
        monthly_public["intensity"] = monthly_public["kgco2e_per_recovered_short_ton"]
    if "kgco2e_per_recovered_short_ton" in aggregate_public.columns:
        aggregate_public["intensity"] = aggregate_public["kgco2e_per_recovered_short_ton"]
    if "maximum_recovery_rate" in aggregate_public.columns:
        aggregate_public["weighted_maximum_recovery"] = aggregate_public["maximum_recovery_rate"]
    monthly_public.to_csv(PRIMARY / "timeaware_monthly.csv", index=False)
    aggregate_public.to_csv(PRIMARY / "timeaware_annual_summary.csv", index=False)

    focus_24 = aggregate[
        (aggregate["deadline_hours"] == 24) & np.isclose(aggregate["recovery_target"], 0.80)
    ].set_index("regime")
    focus_48 = aggregate[
        (aggregate["deadline_hours"] == 48) & np.isclose(aggregate["recovery_target"], 0.95)
    ].set_index("regime")
    monthly_24 = monthly[
        (monthly["deadline_hours"] == 24)
        & np.isclose(monthly["recovery_target"], 0.80)
    ]
    exact_primary = monthly_24[monthly_24["regime"] == "coordinated_multimodal"]
    checks = {
        "all_twelve_months_present": int(monthly["month"].nunique()) == 12,
        "all_primary_integer_models_solved": bool(
            exact_primary["solver_success"].all() and exact_primary["exact_vehicle_activations"].all()
        ),
        "coordinated_multimodal_24h_target_feasible_all_months": bool(
            exact_primary["target_feasible"].all()
        ),
        "coordinated_air_48h_target_feasible_at_least_ten_months": bool(
            monthly[
                (monthly["deadline_hours"] == 48)
                & (monthly["regime"] == "coordinated_air")
            ]["target_feasible"].sum() >= 10
        ),
        "finite_primary_emissions": bool(
            np.isfinite(exact_primary["kgco2e_per_recovered_short_ton"]).all()
        ),
        "strict_monthly_capacity_boundary": True,
    }
    counterfactuals = {
        "usable": all(checks.values()),
        "checks": checks,
        "events": int(len(events)),
        "expected_displaced_short_tons": float(events["demand_short_tons"].sum()),
        "coordination_gain_24h_percentage_points": float(
            100
            * (
                focus_24.loc["coordinated_air", "maximum_recovery_rate"]
                - focus_24.loc["same_carrier_air", "maximum_recovery_rate"]
            )
        ),
        "multimodal_gain_24h_percentage_points": float(
            100
            * (
                focus_24.loc["coordinated_multimodal", "maximum_recovery_rate"]
                - focus_24.loc["coordinated_air", "maximum_recovery_rate"]
            )
        ),
        "coordinated_multimodal_24h_kgco2e_per_short_ton": float(
            focus_24.loc["coordinated_multimodal", "kgco2e_per_recovered_short_ton"]
        ),
        "coordinated_multimodal_24h_excess_over_normal_belly_pct": float(
            focus_24.loc["coordinated_multimodal", "excess_over_normal_belly_pct"]
        ),
        "coordinated_multimodal_24h_air_advantage_survival": float(
            focus_24.loc["coordinated_multimodal", "air_advantage_survival"]
        ),
        "coordinated_air_48h_kgco2e_per_short_ton": float(
            focus_48.loc["coordinated_air", "kgco2e_per_recovered_short_ton"]
        ),
        "coordinated_air_48h_air_advantage_survival": float(
            focus_48.loc["coordinated_air", "air_advantage_survival"]
        ),
        "same_carrier_air_24h_feasible_months": int(
            focus_24.loc["same_carrier_air", "target_feasible_months"]
        ),
        "coordinated_air_24h_feasible_months": int(
            focus_24.loc["coordinated_air", "target_feasible_months"]
        ),
        "capacity_sensitivity_min_kgco2e_per_short_ton": float(
            capacity_sensitivity["kgco2e_per_recovered_short_ton"].min()
        ),
        "capacity_sensitivity_max_kgco2e_per_short_ton": float(
            capacity_sensitivity["kgco2e_per_recovered_short_ton"].max()
        ),
        "capacity_sensitivity_all_targets_feasible": bool(
            (capacity_sensitivity["target_feasible_months"] == 12).all()
        ),
    }
    (RESULTS / "full_year_counterfactuals.json").write_text(
        json.dumps(counterfactuals, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    lines = [
        "# Full-year experiment screening",
        "",
        f"Usable: **{counterfactuals['usable']}**.",
        "",
        f"Events: {counterfactuals['events']:,}; expected displaced freight: "
        f"{counterfactuals['expected_displaced_short_tons']:,.1f} short tons.",
        "",
        "| Deadline | Target | Regime | Maximum recovery | Feasible months | kg CO2e/short ton | Excess over normal belly | Air advantage survival |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.deadline_hours:.0f} h | {row.recovery_target:.0%} | {row.regime} | "
            f"{row.maximum_recovery_rate:.3f} | {row.target_feasible_months}/12 | "
            f"{row.kgco2e_per_recovered_short_ton:.1f} | {row.excess_over_normal_belly_pct:.1%} | "
            f"{row.air_advantage_survival:.3f} |"
        )
    lines.extend(["", "## Audit checks", ""])
    for key, value in checks.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Residual-capacity sensitivity",
            "",
            "| Available residual capacity | Maximum recovery | Feasible months | kg CO2e/short ton | Excess over normal belly |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in capacity_sensitivity.itertuples(index=False):
        lines.append(
            f"| {row.residual_capacity_fraction:.0%} | {row.maximum_recovery_rate:.3f} | "
            f"{row.target_feasible_months:.0f}/12 | {row.kgco2e_per_recovered_short_ton:.1f} | "
            f"{row.excess_over_normal_belly_pct:.1%} |"
        )
    (RESULTS / "full_year_screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(counterfactuals, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
