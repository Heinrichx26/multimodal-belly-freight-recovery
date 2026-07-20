from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_time_expanded_recovery" / "sensitivity_parts"


def run_month(
    month: int,
    capacity_fraction: float,
    time_limit_seconds: float,
) -> dict[str, object]:
    factors = base.read_epa_factors()
    road = model.road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = model.load_airports()
    config = model.ExperimentConfig(residual_capacity_fraction=capacity_fraction)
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
    arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        24,
        "coordinated_multimodal",
        config,
        road,
    )
    maximum_result = model.solve(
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
    maximum_recovery = float(np.maximum(maximum_result.x[: len(arcs)], 0.0).sum())
    demand = float(events["demand_short_tons"].sum())
    floor = 0.80 * demand
    feasible = maximum_recovery >= floor - 1e-7
    if feasible:
        result = model.solve(
            events,
            flights,
            arcs,
            activations,
            recovery_floor=floor,
            maximize_recovery=False,
            integer_vehicles=True,
            time_limit_seconds=time_limit_seconds,
            mip_relative_gap=1e-5,
        )
        exact = True
    else:
        result = model.solve(
            events,
            flights,
            arcs,
            activations,
            recovery_floor=max(0.0, maximum_recovery - 1e-6),
            maximize_recovery=False,
            integer_vehicles=True,
            time_limit_seconds=time_limit_seconds,
            mip_relative_gap=1e-7,
        )
        exact = False
    summary, _ = model.summarize_solution(
        result,
        events,
        flights,
        arcs,
        activations,
        factors.aircraft_kgco2e_per_tonne_km,
        24,
        0.80,
        "coordinated_multimodal",
        maximum_recovery,
        feasible,
        integer_vehicles=True,
    )
    summary.update(
        {
            "year": 2025,
            "month": month,
            "residual_capacity_fraction": capacity_fraction,
            "exact_vehicle_activations": exact,
        }
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Residual belly-capacity sensitivity")
    parser.add_argument("--months", default="all")
    parser.add_argument("--capacity-fraction", required=True, type=float)
    parser.add_argument("--time-limit-seconds", type=float, default=600.0)
    parser.add_argument("--output-subdir", default="sensitivity_parts")
    args = parser.parse_args()
    global RESULTS
    RESULTS = ROOT / "results" / "trd_time_expanded_recovery" / args.output_subdir
    months = base.parse_months(args.months)
    RESULTS.mkdir(parents=True, exist_ok=True)
    label = f"capacity_{int(round(args.capacity_fraction * 100)):02d}pct"
    for month in months:
        print(f"START {label} 2025-{month:02d}", flush=True)
        summary = run_month(month, args.capacity_fraction, args.time_limit_seconds)
        pd.DataFrame([summary]).to_csv(
            RESULTS / f"{label}_month_{month:02d}.csv", index=False
        )
        print(
            f"DONE {label} 2025-{month:02d}: max={summary['maximum_recovery_rate']:.3f}, "
            f"feasible={summary['target_feasible']}, kg/t={summary['kgco2e_per_recovered_short_ton']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
