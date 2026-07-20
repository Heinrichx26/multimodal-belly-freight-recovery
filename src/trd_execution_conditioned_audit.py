"""Audit recovery feasibility after applying observed flight arrival delays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_execution_conditioned_audit"


def solve_case(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    factors: base.EmissionFactors,
    deadline: int,
    target: float,
    time_limit_seconds: float,
) -> dict[str, object]:
    demand = float(events["demand_short_tons"].sum())
    integer_vehicles = True
    maximum_result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=None,
        maximize_recovery=True,
        integer_vehicles=integer_vehicles,
        time_limit_seconds=time_limit_seconds,
        mip_relative_gap=1e-7,
    )
    maximum_recovery = (
        0.0
        if maximum_result is None or maximum_result.x is None
        else float(np.maximum(maximum_result.x[: len(arcs)], 0.0).sum())
    )
    floor = target * demand
    feasible = maximum_recovery >= floor - 1e-7
    requested_floor = floor if feasible else max(0.0, maximum_recovery - 1e-6)
    result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=requested_floor,
        maximize_recovery=False,
        integer_vehicles=integer_vehicles,
        time_limit_seconds=time_limit_seconds,
        mip_relative_gap=1e-7,
    )
    summary, _ = model.summarize_solution(
        result,
        events,
        flights,
        arcs,
        activations,
        factors.aircraft_kgco2e_per_tonne_km,
        deadline,
        target,
        "coordinated_multimodal",
        maximum_recovery,
        feasible,
        integer_vehicles=integer_vehicles,
    )
    return summary


def execution_feasible_arcs(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    deadline_hours: int,
    config: model.ExperimentConfig,
) -> pd.DataFrame:
    if arcs.empty:
        return arcs.copy()
    event_lookup = events.set_index("event_id")
    flight_lookup = flights.set_index("flight_id")
    activation_lookup = activations.set_index("activation_id") if not activations.empty else None
    keep = np.ones(len(arcs), dtype=bool)
    for position, arc in enumerate(arcs.itertuples(index=False)):
        if pd.isna(arc.flight_id):
            continue
        flight = flight_lookup.loc[int(arc.flight_id)]
        event = event_lookup.loc[int(arc.event_id)]
        delay_minutes = max(0.0, float(flight.get("arr_delay_minutes", 0.0)))
        final_arrival = pd.Timestamp(flight["scheduled_arrival"]) + pd.Timedelta(minutes=delay_minutes)
        if arc.mode == "destination_air_ground":
            if activation_lookup is None or pd.isna(arc.activation_id):
                keep[position] = False
                continue
            activation = activation_lookup.loc[int(arc.activation_id)]
            final_arrival += pd.Timedelta(
                hours=config.transfer_handling_hours
                + float(activation["road_distance_miles"]) / config.road_speed_mph
            )
        deadline = pd.Timestamp(event["scheduled_departure"]) + pd.Timedelta(hours=deadline_hours)
        keep[position] = final_arrival <= deadline
    return arcs.loc[keep].copy().reset_index(drop=True).assign(arc_id=lambda frame: np.arange(len(frame), dtype=int))


def run_month(month: int, time_limit_seconds: float) -> dict[str, object]:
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
    current, candidates = base.load_schedule_window(
        2025,
        month,
        include_following=config.allow_cross_month_recovery,
    )
    events = model.build_events(current, service)
    flights = model.build_recovery_flights(candidates, service)
    scheduled_arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        24,
        "coordinated_multimodal",
        config,
        road,
    )
    conditioned_arcs = execution_feasible_arcs(
        events, flights, scheduled_arcs, activations, 24, config
    )
    primary = pd.read_csv(
        ROOT / "results" / "trd_time_expanded_recovery" / "full_year_monthly_scenarios.csv"
    )
    scheduled = primary[
        (primary["month"] == month)
        & (primary["deadline_hours"] == 24)
        & np.isclose(primary["recovery_target"], 0.80)
        & (primary["regime"] == "coordinated_multimodal")
    ]
    if len(scheduled) != 1:
        raise ValueError(f"Expected one primary result for month {month}")
    scheduled = scheduled.iloc[0].to_dict()
    conditioned = solve_case(
        events,
        flights,
        conditioned_arcs,
        activations,
        factors,
        24,
        0.80,
        time_limit_seconds,
    )
    return {
        "year": 2025,
        "month": month,
        "events": int(len(events)),
        "demand_short_tons": float(events["demand_short_tons"].sum()),
        "operated_candidate_flights": int(len(flights)),
        "arr_delay_median_minutes": float(flights["arr_delay_minutes"].median()),
        "arr_delay_p90_minutes": float(flights["arr_delay_minutes"].quantile(0.90)),
        "arr_delay_p95_minutes": float(flights["arr_delay_minutes"].quantile(0.95)),
        "arrival_delay_at_most_15min_share": float((flights["arr_delay_minutes"] <= 15).mean()),
        "scheduled_arcs": int(len(scheduled_arcs)),
        "execution_conditioned_arcs": int(len(conditioned_arcs)),
        "execution_conditioned_arc_share": float(len(conditioned_arcs) / len(scheduled_arcs))
        if len(scheduled_arcs)
        else np.nan,
        "scheduled_target_feasible": bool(scheduled["target_feasible"]),
        "execution_conditioned_target_feasible": bool(conditioned["target_feasible"]),
        "scheduled_maximum_recovery_rate": float(scheduled["maximum_recovery_rate"]),
        "execution_conditioned_maximum_recovery_rate": float(
            conditioned["maximum_recovery_rate"]
        ),
        "scheduled_kgco2e_per_recovered_short_ton": float(
            scheduled["kgco2e_per_recovered_short_ton"]
        ),
        "execution_conditioned_kgco2e_per_recovered_short_ton": float(
            conditioned["kgco2e_per_recovered_short_ton"]
        ),
        "scheduled_solver_success": bool(scheduled["solver_success"]),
        "execution_conditioned_solver_success": bool(conditioned["solver_success"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execution-conditioned recovery audit")
    parser.add_argument("--months", default="1")
    parser.add_argument("--label", default="smoke")
    parser.add_argument("--time-limit-seconds", type=float, default=600.0)
    args = parser.parse_args()
    months = base.parse_months(args.months)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for month in months:
        print(f"START execution audit 2025-{month:02d}", flush=True)
        row = run_month(month, args.time_limit_seconds)
        rows.append(row)
        print(f"DONE execution audit 2025-{month:02d}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
    screening = {
        "months": len(frame),
        "scheduled_feasible_months": int(frame["scheduled_target_feasible"].sum()),
        "execution_conditioned_feasible_months": int(
            frame["execution_conditioned_target_feasible"].sum()
        ),
        "minimum_execution_conditioned_arc_share": float(
            frame["execution_conditioned_arc_share"].min()
        ),
        "all_solver_success": bool(
            frame["scheduled_solver_success"].all()
            and frame["execution_conditioned_solver_success"].all()
        ),
    }
    (RESULTS / f"{args.label}_screening.json").write_text(
        json.dumps(screening, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))
    print(json.dumps(screening, indent=2))


if __name__ == "__main__":
    main()
