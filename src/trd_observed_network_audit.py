"""Audit recovery with current lane outcomes and observed flight execution."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import trd_execution_conditioned_audit as execution
import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_observed_network_audit"
KEYS = ["UNIQUE_CARRIER", "ORIGIN", "DEST"]


def apply_current_lane_demand(
    events: pd.DataFrame, current_service: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    demand = current_service[KEYS + ["cargo_lb_per_departure"]].rename(
        columns={"cargo_lb_per_departure": "current_cargo_lb_per_departure"}
    )
    updated = events.merge(demand, on=KEYS, how="left")
    matched = updated["current_cargo_lb_per_departure"].notna()
    prior_total = float(updated["demand_short_tons"].sum())
    matched_prior = float(updated.loc[matched, "demand_short_tons"].sum())
    updated.loc[matched, "demand_short_tons"] = (
        updated.loc[matched, "current_cargo_lb_per_departure"] / base.LB_PER_SHORT_TON
    )
    updated = updated[updated["demand_short_tons"] > 0].copy().reset_index(drop=True)
    updated["event_id"] = np.arange(len(updated), dtype=int)
    current_total = float(updated["demand_short_tons"].sum())
    diagnostics = {
        "matched_event_share": float(matched.mean()),
        "matched_prior_demand_share": matched_prior / prior_total if prior_total else math.nan,
        "prior_demand_short_tons": prior_total,
        "current_lane_demand_short_tons": current_total,
        "current_to_prior_demand_ratio": current_total / prior_total if prior_total else math.nan,
    }
    return updated, diagnostics


def solve_maximum_recovery(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    airports: pd.DataFrame,
    config: model.ExperimentConfig,
    road: model.RoadFactors,
    observed_execution: bool,
    time_limit_seconds: float,
) -> dict[str, object]:
    arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        24,
        "coordinated_multimodal",
        config,
        road,
    )
    scheduled_path_count = len(arcs)
    if observed_execution:
        arcs = execution.execution_feasible_arcs(
            events, flights, arcs, activations, 24, config
        )
    result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=None,
        maximize_recovery=True,
        integer_vehicles=True,
        time_limit_seconds=time_limit_seconds,
        mip_relative_gap=1e-7,
    )
    recovered = (
        0.0
        if result is None or result.x is None
        else float(np.maximum(result.x[: len(arcs)], 0.0).sum())
    )
    demand = float(events["demand_short_tons"].sum())
    return {
        "events": int(len(events)),
        "candidate_flights": int(len(flights)),
        "scheduled_candidate_paths": int(scheduled_path_count),
        "retained_candidate_paths": int(len(arcs)),
        "retained_path_share": len(arcs) / scheduled_path_count if scheduled_path_count else math.nan,
        "demand_short_tons": demand,
        "maximum_recoverable_short_tons": recovered,
        "maximum_recovery_rate": recovered / demand if demand else math.nan,
        "target_feasible": bool(recovered >= 0.80 * demand - 1e-7),
        "solution_completed": bool(result is not None and result.x is not None),
    }


def run_month(month: int, time_limit_seconds: float) -> list[dict[str, object]]:
    factors = base.read_epa_factors()
    road = model.road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = model.load_airports()
    central = model.ExperimentConfig()
    restrictive_geometry = replace(
        central,
        road_circuity=1.30,
        road_speed_mph=45.0,
        road_terminal_hours=4.0,
        transfer_handling_hours=3.0,
        alternate_airport_radius_miles=150.0,
        alternate_airports_per_side=2,
        flights_per_alternate=2,
    )
    joint_envelope = replace(restrictive_geometry, residual_capacity_fraction=0.25)
    prior_year, prior_month = base.prior_period(2025, month)
    prior_service_central, _ = base.read_t100_service(
        prior_year,
        prior_month,
        grid,
        passenger_mass_lb=central.passenger_mass_lb,
        capacity_availability=central.residual_capacity_fraction,
    )
    prior_service_low_capacity, _ = base.read_t100_service(
        prior_year,
        prior_month,
        grid,
        passenger_mass_lb=joint_envelope.passenger_mass_lb,
        capacity_availability=joint_envelope.residual_capacity_fraction,
    )
    current_service, _ = base.read_t100_service(2025, month, grid)
    current, candidates = base.load_schedule_window(2025, month, include_following=False)
    prior_events = model.build_events(current, prior_service_central)
    current_events, demand_info = apply_current_lane_demand(prior_events, current_service)
    central_flights = model.build_recovery_flights(candidates, prior_service_central)
    low_capacity_flights = model.build_recovery_flights(candidates, prior_service_low_capacity)
    cases = [
        ("current_lane_demand", central_flights, central, False),
        ("current_lane_demand_with_observed_delays", central_flights, central, True),
        ("restrictive_ground_geometry", central_flights, restrictive_geometry, False),
        ("joint_observed_operational_envelope", low_capacity_flights, joint_envelope, True),
    ]
    rows = []
    for case, flights, config, observed_execution in cases:
        print(f"  START {case}", flush=True)
        result = solve_maximum_recovery(
            current_events,
            flights,
            airports,
            config,
            road,
            observed_execution,
            time_limit_seconds,
        )
        result.update(
            {
                "year": 2025,
                "month": month,
                "case": case,
                "capacity_fraction": config.residual_capacity_fraction,
                "observed_arrival_delays": observed_execution,
                "road_circuity": config.road_circuity,
                "road_speed_mph": config.road_speed_mph,
                "road_terminal_hours": config.road_terminal_hours,
                "transfer_handling_hours": config.transfer_handling_hours,
                "alternate_airport_radius_miles": config.alternate_airport_radius_miles,
                "alternate_airports_per_side": config.alternate_airports_per_side,
                "flights_per_alternate": config.flights_per_alternate,
                **demand_info,
            }
        )
        rows.append(result)
        print(
            f"  DONE {case}: maximum recovery={result['maximum_recovery_rate']:.4f}",
            flush=True,
        )
    return rows


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    cases = {}
    for case, group in frame.groupby("case"):
        total_demand = float(group["demand_short_tons"].sum())
        total_recovered = float(group["maximum_recoverable_short_tons"].sum())
        cases[case] = {
            "months": int(len(group)),
            "target_feasible_months": int(group["target_feasible"].sum()),
            "minimum_monthly_recovery_rate": float(group["maximum_recovery_rate"].min()),
            "exposure_weighted_maximum_recovery_rate": (
                total_recovered / total_demand if total_demand else math.nan
            ),
            "minimum_retained_path_share": float(group["retained_path_share"].min()),
            "all_solutions_completed": bool(group["solution_completed"].all()),
        }
    return {"cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description="Observed-network recovery audit")
    parser.add_argument("--months", default="1")
    parser.add_argument("--label", default="smoke")
    parser.add_argument("--time-limit-seconds", type=float, default=300.0)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for month in base.parse_months(args.months):
        print(f"START 2025-{month:02d}", flush=True)
        rows.extend(run_month(month, args.time_limit_seconds))
        frame = pd.DataFrame(rows)
        summary = summarize(frame)
        frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
        (RESULTS / f"{args.label}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    print(frame[["month", "case", "maximum_recovery_rate", "target_feasible"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
