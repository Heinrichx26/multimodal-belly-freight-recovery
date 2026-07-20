from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_time_expanded_recovery" / "full_year_parts"


def solve_scenario(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    airports: pd.DataFrame,
    factors: base.EmissionFactors,
    road: model.RoadFactors,
    config: model.ExperimentConfig,
    deadline: int,
    target: float,
    regime: str,
    exact_target: bool,
    time_limit_seconds: float,
) -> dict[str, object]:
    print(f"  BUILD {deadline}h {target:.0%} {regime}", flush=True)
    arcs, activations = model.build_arcs(
        events, flights, airports, deadline, regime, config, road
    )
    maximum_result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=None,
        maximize_recovery=True,
        integer_vehicles=exact_target,
        time_limit_seconds=time_limit_seconds,
    )
    maximum_recovery = (
        0.0
        if maximum_result is None or maximum_result.x is None
        else float(np.maximum(maximum_result.x[: len(arcs)], 0.0).sum())
    )
    demand = float(events["demand_short_tons"].sum())
    floor = target * demand
    feasible = maximum_recovery >= floor - 1e-7
    if feasible:
        result = model.solve(
            events,
            flights,
            arcs,
            activations,
            recovery_floor=floor,
            maximize_recovery=False,
            integer_vehicles=exact_target,
            time_limit_seconds=time_limit_seconds,
        )
    else:
        result = model.solve(
            events,
            flights,
            arcs,
            activations,
            recovery_floor=max(0.0, maximum_recovery - 1e-6),
            maximize_recovery=False,
            integer_vehicles=exact_target,
            time_limit_seconds=time_limit_seconds,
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
        regime,
        maximum_recovery,
        feasible,
        integer_vehicles=exact_target,
    )
    summary["exact_vehicle_activations"] = exact_target
    print(
        f"    DONE max={summary['maximum_recovery_rate']:.3f} "
        f"actual={summary['recovery_rate']:.3f} kg/t={summary['kgco2e_per_recovered_short_ton']:.1f}",
        flush=True,
    )
    return summary


def run_month(month: int, time_limit_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    rows: list[dict[str, object]] = []

    air_results: dict[tuple[int, str], dict[str, object]] = {}
    for deadline, target in ((24, 0.80), (48, 0.95)):
        for regime in ("same_carrier_air", "coordinated_air"):
            summary = solve_scenario(
                events,
                flights,
                airports,
                factors,
                road,
                config,
                deadline,
                target,
                regime,
                exact_target=False,
                time_limit_seconds=time_limit_seconds,
            )
            air_results[(deadline, regime)] = summary
            rows.append(summary)

        coordinated_air = air_results[(deadline, "coordinated_air")]
        exact_multimodal = True
        summary = solve_scenario(
            events,
            flights,
            airports,
            factors,
            road,
            config,
            deadline,
            target,
            "coordinated_multimodal",
            exact_target=exact_multimodal,
            time_limit_seconds=time_limit_seconds,
        )
        summary["incumbent_source"] = "multimodal_solution"
        rows.append(summary)

    summary_frame = pd.DataFrame(rows)
    summary_frame["year"] = 2025
    summary_frame["month"] = month
    events = events.copy()
    events["year"] = 2025
    events["month"] = month
    return summary_frame, events


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted full-year TRD recovery experiment")
    parser.add_argument("--months", default="1")
    parser.add_argument("--time-limit-seconds", type=float, default=600.0)
    parser.add_argument("--output-subdir", default="full_year_parts_strict")
    args = parser.parse_args()
    months = base.parse_months(args.months)
    output_dir = ROOT / "results" / "trd_time_expanded_recovery" / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    for month in months:
        print(f"START 2025-{month:02d}", flush=True)
        summary, events = run_month(month, args.time_limit_seconds)
        summary.to_csv(output_dir / f"month_{month:02d}_summary.csv", index=False)
        events.to_csv(output_dir / f"month_{month:02d}_events.csv", index=False)
        print(f"FINISH 2025-{month:02d}", flush=True)


if __name__ == "__main__":
    main()
