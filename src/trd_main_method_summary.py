"""Summarize common-boundary monthly recovery experiments and bootstrap month effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TIME_EXPANDED = ROOT / "results" / "trd_time_expanded_recovery"
MAIN_RESULTS = ROOT / "results" / "trd_main_method"


def load_primary_monthly() -> pd.DataFrame:
    monthly = pd.read_csv(TIME_EXPANDED / "full_year_monthly_scenarios.csv")
    focus = monthly[
        (monthly["deadline_hours"] == 24)
        & np.isclose(monthly["recovery_target"], 0.80)
        & monthly["regime"].isin(
            ["same_carrier_air", "coordinated_air", "coordinated_multimodal"]
        )
    ].copy()
    focus["comparison"] = focus["regime"]
    focus["comparison_emissions_basis"] = "exact_integer"
    return focus


def load_ablation(pattern: str) -> pd.DataFrame:
    files = sorted(MAIN_RESULTS.glob(pattern))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    frame = frame[
        frame["integer_vehicles"].astype(str).str.lower().eq("true")
    ].copy()
    frame["comparison"] = frame["variant"]
    return frame


def bootstrap_difference(
    values: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    estimates = values[draws].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comparison, group in frame.groupby("comparison"):
        demand = float(group["demand_short_tons"].sum())
        recovered = float(group["recovered_short_tons"].sum())
        emissions = float(group["recovery_kgco2e"].sum())
        normal = float(group["normal_belly_kgco2e"].sum())
        feasible = group[group["target_feasible"].astype(bool)]
        feasible_recovered = float(feasible["recovered_short_tons"].sum())
        feasible_emissions = float(feasible["recovery_kgco2e"].sum())
        feasible_normal = float(feasible["normal_belly_kgco2e"].sum())
        rows.append(
            {
                "comparison": comparison,
                "months": int(group["month"].nunique()),
                "all_solved": bool(group["solver_success"].all()),
                "feasible_months": int(group["target_feasible"].sum()),
                "target_feasible_demand_short_tons": float(feasible["demand_short_tons"].sum()),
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
                "maximum_recovery_rate": float(
                    group["maximum_recoverable_short_tons"].sum() / demand
                ),
                "recovery_rate": float(recovered / demand),
                "kgco2e_per_recovered_short_ton": float(emissions / recovered),
                "excess_over_normal_belly_pct": float(emissions / normal - 1.0),
                "all_months_below_normal": bool(
                    (group["excess_over_normal_belly_pct"] < 0.0).all()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("comparison").reset_index(drop=True)


def paired_effects(frame: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    candidate = frame[frame["comparison"] == "coordinated_multimodal"].set_index("month")
    rows = []
    for comparison, group in frame.groupby("comparison"):
        if comparison == "coordinated_multimodal":
            continue
        other = group.set_index("month")
        months = candidate.index.intersection(other.index).sort_values()
        if len(months) < 3:
            continue
        candidate_slice = candidate.loc[months]
        other_slice = other.loc[months]
        metrics = {
            "maximum_recovery_rate_difference": (
                months,
                candidate_slice["maximum_recovery_rate"].to_numpy(float)
                - other_slice["maximum_recovery_rate"].to_numpy(float),
            )
        }
        feasible_months = [
            month
            for month in months
            if bool(candidate_slice.loc[month, "target_feasible"])
            and bool(other_slice.loc[month, "target_feasible"])
        ]
        if len(feasible_months) >= 3:
            candidate_feasible = candidate.loc[feasible_months]
            other_feasible = other.loc[feasible_months]
            metrics.update(
                {
                    "kgco2e_per_recovered_short_ton_difference": (
                        feasible_months,
                        candidate_feasible["kgco2e_per_recovered_short_ton"].to_numpy(float)
                        - other_feasible["kgco2e_per_recovered_short_ton"].to_numpy(float),
                    ),
                    "excess_over_normal_belly_pct_difference": (
                        feasible_months,
                        candidate_feasible["excess_over_normal_belly_pct"].to_numpy(float)
                        - other_feasible["excess_over_normal_belly_pct"].to_numpy(float),
                    ),
                }
            )
        for index, (metric, (metric_months, values)) in enumerate(metrics.items()):
            estimate, lower, upper = bootstrap_difference(
                values, repetitions, seed + index
            )
            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "months": len(metric_months),
                    "paired_mean_difference": estimate,
                    "bootstrap_lower_95": lower,
                    "bootstrap_upper_95": upper,
                    "candidate_direction_supported": bool(
                        lower > 0.0
                        if metric == "maximum_recovery_rate_difference"
                        else upper < 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize monthly carbon recovery results")
    parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()
    frames = [load_primary_monthly()]
    for pattern in (
        "main_method_ablation_month_*.csv",
        "main_method_ablation_no_collaboration_month_*.csv",
        "main_method_month_*.csv",
    ):
        frame = load_ablation(pattern)
        if not frame.empty:
            frames.append(frame)
    monthly = pd.concat(frames, ignore_index=True, sort=False)
    duplicate = monthly.duplicated(["comparison", "month"], keep="last")
    monthly = monthly.loc[~duplicate].copy()
    summary = aggregate(monthly)
    effects = paired_effects(monthly, args.bootstrap_repetitions, args.seed)
    checks = {
        "candidate_has_twelve_months": int(
            (monthly["comparison"] == "coordinated_multimodal").sum()
        ) == 12,
        "candidate_all_months_solved": bool(
            monthly.loc[
                monthly["comparison"] == "coordinated_multimodal", "solver_success"
            ].all()
        ),
        "candidate_all_months_below_normal": bool(
            monthly.loc[
                monthly["comparison"] == "coordinated_multimodal",
                "excess_over_normal_belly_pct",
            ].lt(0.0).all()
        ),
    }
    MAIN_RESULTS.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(MAIN_RESULTS / "monthly_comparison.csv", index=False)
    summary.to_csv(MAIN_RESULTS / "aggregate_comparison.csv", index=False)
    effects.to_csv(MAIN_RESULTS / "month_bootstrap_effects.csv", index=False)
    payload = {"usable": all(checks.values()), "checks": checks}
    (MAIN_RESULTS / "screening.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    candidate_row = summary[summary["comparison"] == "coordinated_multimodal"].iloc[0]
    report_lines = [
        "# Main-method monthly screening",
        "",
        "The primary unit is a monthly disruption batch. The coordinated multimodal model uses exact integer vehicle activations.",
        "",
        f"- Months: {int(candidate_row['months'])}",
        f"- Feasible months at 80% recovery within 24 h: {int(candidate_row['feasible_months'])}",
        f"- Maximum recoverable share: {candidate_row['maximum_recovery_rate']:.4f}",
        f"- Emissions intensity: {candidate_row['kgco2e_per_recovered_short_ton']:.2f} kg CO2e per recovered short ton",
        f"- Difference from normal belly benchmark: {candidate_row['excess_over_normal_belly_pct']:.2%}",
        "",
        "The paired bootstrap table reports the month-level uncertainty interval for each comparison.",
    ]
    (MAIN_RESULTS / "main_method_screening.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(effects.to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
