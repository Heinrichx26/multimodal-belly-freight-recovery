"""Run common-boundary ablations for the monthly carbon recovery frontier."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model
from pscwdro.recourse import add_emergency_air_recourse


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_main_method"


VARIANTS = {
    "same_carrier_air": {
        "regime": "same_carrier_air",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": False,
    },
    "coordinated_air": {
        "regime": "coordinated_air",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": False,
    },
    "same_carrier_multimodal": {
        "regime": "same_carrier_multimodal",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": True,
    },
    "coordinated_multimodal_no_alternate": {
        "regime": "coordinated_multimodal",
        "alternate_radius_miles": 0.0,
        "integer_vehicles": True,
    },
    "coordinated_multimodal_relaxed_vehicle": {
        "regime": "coordinated_multimodal",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": False,
    },
    "coordinated_multimodal": {
        "regime": "coordinated_multimodal",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": True,
        "pool_shared_ground_movements": False,
    },
    "coordinated_multimodal_dedicated_air": {
        "regime": "coordinated_multimodal",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": True,
        "pool_shared_ground_movements": False,
        "emergency_air": True,
    },
    "coordinated_multimodal_pooled": {
        "regime": "coordinated_multimodal",
        "alternate_radius_miles": 250.0,
        "integer_vehicles": True,
        "pool_shared_ground_movements": True,
    },
}


def solve_variant(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    airports: pd.DataFrame,
    factors: base.EmissionFactors,
    road: model.RoadFactors,
    base_config: model.ExperimentConfig,
    name: str,
    deadline_hours: int,
    recovery_target: float,
    time_limit_seconds: float,
) -> dict[str, object]:
    specification = VARIANTS[name]
    config = replace(
        base_config,
        alternate_airport_radius_miles=float(specification["alternate_radius_miles"]),
        pool_shared_ground_movements=bool(specification.get("pool_shared_ground_movements", False)),
    )
    arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        deadline_hours,
        str(specification["regime"]),
        config,
        road,
    )
    if bool(specification.get("emergency_air", False)):
        grid = base.build_openap_factor_grid(factors)
        arcs, activations = add_emergency_air_recourse(
            events,
            arcs,
            activations,
            grid,
            factors.aircraft_co2e_to_co2_ratio,
        )
    maximum = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=None,
        maximize_recovery=True,
        integer_vehicles=bool(specification["integer_vehicles"]),
        time_limit_seconds=time_limit_seconds,
    )
    maximum_recovery = (
        0.0
        if maximum is None or maximum.x is None
        else float(np.maximum(maximum.x[: len(arcs)], 0.0).sum())
    )
    demand = float(events["demand_short_tons"].sum())
    recovery_floor = recovery_target * demand
    target_feasible = maximum_recovery >= recovery_floor - 1e-7
    result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=(
            recovery_floor if target_feasible else max(0.0, maximum_recovery - 1e-6)
        ),
        maximize_recovery=False,
        integer_vehicles=bool(specification["integer_vehicles"]),
        time_limit_seconds=time_limit_seconds,
    )
    summary, _ = model.summarize_solution(
        result,
        events,
        flights,
        arcs,
        activations,
        factors.aircraft_kgco2e_per_tonne_km,
        deadline_hours,
        recovery_target,
        name,
        maximum_recovery,
        target_feasible,
        integer_vehicles=bool(specification["integer_vehicles"]),
    )
    summary.update(
        {
            "variant": name,
            "base_regime": specification["regime"],
            "alternate_radius_miles": specification["alternate_radius_miles"],
            "integer_vehicles": specification["integer_vehicles"],
            "emergency_air": bool(specification.get("emergency_air", False)),
            "arcs": len(arcs),
            "vehicle_activation_variables": len(activations),
            "comparison_kgco2e_per_recovered_short_ton": (
                summary["kgco2e_per_recovered_short_ton"]
                if bool(specification["integer_vehicles"])
                else summary["relaxed_kgco2e_per_recovered_short_ton"]
            ),
            "comparison_emissions_basis": (
                "exact_integer" if bool(specification["integer_vehicles"]) else "continuous_lower_bound"
            ),
        }
    )
    return summary


def run_month(
    month: int,
    variants: list[str],
    deadline_hours: int,
    recovery_target: float,
    time_limit_seconds: float,
) -> pd.DataFrame:
    factors = base.read_epa_factors()
    road = model.road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = model.load_airports()
    config = model.ExperimentConfig(residual_capacity_fraction=0.50)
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
    rows = []
    for name in variants:
        print(f"START {month:02d} {name}", flush=True)
        summary = solve_variant(
            events,
            flights,
            airports,
            factors,
            road,
            config,
            name,
            deadline_hours,
            recovery_target,
            time_limit_seconds,
        )
        summary.update({"year": 2025, "month": month})
        rows.append(summary)
        print(
            f"DONE {month:02d} {name} feasible={summary['target_feasible']} "
            f"recovery={summary['recovery_rate']:.3f} "
            f"kg/t={summary['kgco2e_per_recovered_short_ton']:.1f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monthly main-method comparison and ablation")
    parser.add_argument("--months", default="1")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--deadline-hours", type=int, default=24)
    parser.add_argument("--recovery-target", type=float, default=0.80)
    parser.add_argument("--time-limit-seconds", type=float, default=240.0)
    parser.add_argument("--label", default="main_method")
    args = parser.parse_args()
    months = base.parse_months(args.months)
    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    for month in months:
        frame = run_month(
            month,
            variants,
            args.deadline_hours,
            args.recovery_target,
            args.time_limit_seconds,
        )
        frame.to_csv(RESULTS / f"{args.label}_month_{month:02d}.csv", index=False)
        print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
