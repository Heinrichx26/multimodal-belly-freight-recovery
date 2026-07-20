"""Evaluate a transparent earliest-cancellation greedy recovery policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_greedy_policy"
PRIMARY_RESULTS = ROOT / "results" / "primary_summary" / "timeaware_monthly.csv"


def allocate_month(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    target: float,
) -> dict[str, object]:
    if arcs.empty:
        return {"recovered_short_tons": 0.0, "recovery_kgco2e": 0.0}

    flight_capacity = flights.set_index("flight_id")["usable_residual_tons"].to_dict()
    activation_payload = (
        activations.set_index("activation_id")["payload_per_vehicle_short_tons"].to_dict()
        if not activations.empty
        else {}
    )
    activation_fixed = (
        activations.set_index("activation_id")["fixed_kgco2e_per_vehicle"].to_dict()
        if not activations.empty
        else {}
    )
    event_remaining = events.set_index("event_id")["demand_short_tons"].astype(float).to_dict()
    flight_remaining = {int(key): float(value) for key, value in flight_capacity.items()}
    activation_used = {int(key): 0.0 for key in activation_payload}
    allocated = np.zeros(len(arcs), dtype=float)
    order = events.sort_values(["scheduled_departure", "event_id"])["event_id"].astype(int)
    demand = float(events["demand_short_tons"].sum())
    required_recovery = target * demand
    recovered = 0.0

    for use_ground_paths in (False, True):
        for event_id in order:
            if recovered >= required_recovery - 1e-10:
                break
            remaining = event_remaining[int(event_id)]
            if remaining <= 1e-10:
                continue
            choices = arcs[arcs["event_id"] == int(event_id)].copy()
            if use_ground_paths:
                choices = choices[choices["mode"] != "direct_belly"].copy()
            else:
                choices = choices[choices["mode"] == "direct_belly"].copy()
            if choices.empty:
                continue
            fixed_average = np.zeros(len(choices), dtype=float)
            has_ground = choices["activation_id"].notna().to_numpy()
            if has_ground.any():
                fixed_average[has_ground] = [
                    float(activation_fixed[int(value)])
                    / float(activation_payload[int(value)])
                    for value in choices.loc[has_ground, "activation_id"]
                ]
            choices["priority_kgco2e_per_short_ton"] = (
                choices["variable_kgco2e_per_short_ton"].to_numpy(float) + fixed_average
            )
            choices = choices.sort_values(["priority_kgco2e_per_short_ton", "arc_id"])
            for row in choices.itertuples(index=False):
                if remaining <= 1e-10 or recovered >= required_recovery - 1e-10:
                    break
                upper = min(
                    remaining,
                    float(row.capacity_short_tons),
                    required_recovery - recovered,
                )
                if pd.notna(row.flight_id):
                    flight_id = int(row.flight_id)
                    upper = min(upper, flight_remaining.get(flight_id, 0.0))
                activation_id = None if pd.isna(row.activation_id) else int(row.activation_id)
                if activation_id is not None:
                    payload = float(activation_payload[activation_id])
                    available = max(
                        0.0,
                        (np.floor(activation_used[activation_id] / payload) + 1.0) * payload
                        - activation_used[activation_id],
                    )
                    upper = min(upper, available)
                if upper <= 1e-10:
                    continue
                allocated[int(row.arc_id)] += upper
                remaining -= upper
                recovered += upper
                event_remaining[int(event_id)] = remaining
                if pd.notna(row.flight_id):
                    flight_remaining[int(row.flight_id)] -= upper
                if activation_id is not None:
                    activation_used[activation_id] += upper

    recovered = float(allocated.sum())
    variable = float(
        np.dot(allocated, arcs["variable_kgco2e_per_short_ton"].to_numpy(float))
    )
    fixed = 0.0
    for activation_id, used_tons in activation_used.items():
        if used_tons > 1e-10:
            fixed += float(activation_fixed[activation_id]) * np.ceil(
                used_tons / float(activation_payload[activation_id])
            )
    emissions = variable + fixed
    return {
        "recovered_short_tons": recovered,
        "recovery_rate": recovered / demand if demand else np.nan,
        "target_feasible": recovered >= target * demand - 1e-7,
        "recovery_kgco2e": emissions,
        "kgco2e_per_recovered_short_ton": emissions / recovered if recovered else np.nan,
        "direct_belly_short_tons": float(
            allocated[arcs["mode"].eq("direct_belly").to_numpy()].sum()
        ),
        "ground_involving_short_tons": float(
            allocated[~arcs["mode"].eq("direct_belly").to_numpy()].sum()
        ),
    }


def run_month(month: int, deadline: int, target: float) -> dict[str, object]:
    factors = base.read_epa_factors()
    road = model.road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = model.load_airports()
    config = model.ExperimentConfig()
    source_year, source_month = base.prior_period(2025, month)
    service, _ = base.read_t100_service(
        source_year,
        source_month,
        grid,
        passenger_mass_lb=config.passenger_mass_lb,
        capacity_availability=config.residual_capacity_fraction,
    )
    current, candidates = base.load_schedule_window(2025, month)
    events = model.build_events(current, service)
    flights = model.build_recovery_flights(candidates, service)
    arcs, activations = model.build_arcs(
        events, flights, airports, deadline, "coordinated_multimodal", config, road
    )
    result = allocate_month(events, flights, arcs, activations, target)
    result.update({"year": 2025, "month": month, "deadline_hours": deadline, "recovery_target": target})
    result["events"] = int(len(events))
    result["demand_short_tons"] = float(events["demand_short_tons"].sum())
    result["arcs"] = int(len(arcs))
    result["vehicle_movements"] = int(len(activations))
    return result


def summarize_comparison(frame: pd.DataFrame, label: str) -> None:
    if len(frame) != 12 or not PRIMARY_RESULTS.exists():
        return
    primary = pd.read_csv(PRIMARY_RESULTS)
    primary = primary[
        (primary["deadline_hours"] == 24)
        & np.isclose(primary["recovery_target"], 0.80)
        & (primary["comparison"] == "coordinated_multimodal")
    ].copy()
    merged = frame.merge(
        primary[["month", "kgco2e_per_recovered_short_ton"]],
        on="month",
        how="inner",
        suffixes=("_sequential", "_optimized"),
    )
    if len(merged) != 12:
        return
    differences = (
        merged["kgco2e_per_recovered_short_ton_sequential"]
        - merged["kgco2e_per_recovered_short_ton_optimized"]
    ).to_numpy(float)
    rng = np.random.default_rng(20260713)
    draws = rng.integers(0, len(differences), size=(20000, len(differences)))
    estimates = differences[draws].mean(axis=1)
    sequential_intensity = float(
        frame["recovery_kgco2e"].sum() / frame["recovered_short_tons"].sum()
    )
    optimized_intensity = float(
        primary["recovery_kgco2e"].sum() / primary["recovered_short_tons"].sum()
    )
    summary = {
        "months": 12,
        "sequential_feasible_months": int(frame["target_feasible"].sum()),
        "optimized_feasible_months": int(primary["target_feasible"].sum()),
        "sequential_kgco2e_per_recovered_short_ton": sequential_intensity,
        "optimized_kgco2e_per_recovered_short_ton": optimized_intensity,
        "weighted_difference_kgco2e_per_recovered_short_ton": (
            sequential_intensity - optimized_intensity
        ),
        "weighted_reduction_from_sequential_pct": (
            1.0 - optimized_intensity / sequential_intensity
        ),
        "paired_monthly_mean_difference": float(differences.mean()),
        "paired_bootstrap_lower_95": float(np.quantile(estimates, 0.025)),
        "paired_bootstrap_upper_95": float(np.quantile(estimates, 0.975)),
        "optimized_lower_in_all_months": bool((differences > 0).all()),
    }
    merged["difference_kgco2e_per_recovered_short_ton"] = differences
    merged.to_csv(RESULTS / f"{label}_comparison.csv", index=False)
    (RESULTS / f"{label}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy recovery-policy comparison")
    parser.add_argument("--months", default="1")
    parser.add_argument("--deadline-hours", type=int, default=24)
    parser.add_argument("--recovery-target", type=float, default=0.80)
    parser.add_argument("--label", default="greedy")
    parser.add_argument("--summarize-existing", action="store_true")
    args = parser.parse_args()
    output = RESULTS / f"{args.label}_monthly.csv"
    if args.summarize_existing:
        summarize_comparison(pd.read_csv(output), args.label)
        return
    months = base.parse_months(args.months)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for month in months:
        print(f"START greedy 2025-{month:02d}", flush=True)
        rows.append(run_month(month, args.deadline_hours, args.recovery_target))
        print(f"DONE greedy 2025-{month:02d}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    summarize_comparison(frame, args.label)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
