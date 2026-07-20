"""Joint audit of demand, residual capacity, and observed arrival timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_execution_conditioned_audit as execution
import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_joint_stress_audit"


def run_month(
    month: int,
    capacity_fraction: float,
    demand_multiplier: float,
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
    events["demand_short_tons"] *= demand_multiplier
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
    conditioned_arcs = execution.execution_feasible_arcs(
        events,
        flights,
        scheduled_arcs,
        activations,
        24,
        config,
    )
    maximum_result = model.solve(
        events,
        flights,
        conditioned_arcs,
        activations,
        recovery_floor=None,
        maximize_recovery=True,
        integer_vehicles=True,
        time_limit_seconds=time_limit_seconds,
        mip_relative_gap=1e-7,
    )
    maximum_recovery = (
        0.0
        if maximum_result is None or maximum_result.x is None
        else float(
            np.maximum(maximum_result.x[: len(conditioned_arcs)], 0.0).sum()
        )
    )
    demand = float(events["demand_short_tons"].sum())
    return {
        "year": 2025,
        "month": month,
        "events": int(len(events)),
        "capacity_fraction": capacity_fraction,
        "demand_multiplier": demand_multiplier,
        "demand_short_tons": demand,
        "operated_candidate_flights": int(len(flights)),
        "scheduled_arcs": int(len(scheduled_arcs)),
        "execution_conditioned_arcs": int(len(conditioned_arcs)),
        "retained_arc_share": (
            float(len(conditioned_arcs) / len(scheduled_arcs))
            if len(scheduled_arcs)
            else np.nan
        ),
        "maximum_recoverable_short_tons": maximum_recovery,
        "maximum_recovery_rate": maximum_recovery / demand,
        "target_feasible": maximum_recovery >= 0.80 * demand - 1e-7,
        "solver_success": bool(
            maximum_result is not None and maximum_result.success
        ),
    }


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    demand = float(frame["demand_short_tons"].sum())
    return {
        "months": int(len(frame)),
        "capacity_fraction": float(frame["capacity_fraction"].iloc[0]),
        "demand_multiplier": float(frame["demand_multiplier"].iloc[0]),
        "target_feasible_months": int(frame["target_feasible"].sum()),
        "all_solver_runs_successful": bool(frame["solver_success"].all()),
        "minimum_retained_arc_share": float(frame["retained_arc_share"].min()),
        "weighted_maximum_recovery_rate": float(
            frame["maximum_recoverable_short_tons"].sum() / demand
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint recovery stress audit")
    parser.add_argument("--months", default="1")
    parser.add_argument("--capacity-fraction", type=float, default=0.25)
    parser.add_argument("--demand-multiplier", type=float, default=1.20)
    parser.add_argument("--time-limit-seconds", type=float, default=600.0)
    parser.add_argument("--label", default="smoke")
    args = parser.parse_args()

    months = base.parse_months(args.months)
    rows = []
    for month in months:
        print(f"START joint stress 2025-{month:02d}", flush=True)
        rows.append(
            run_month(
                month,
                args.capacity_fraction,
                args.demand_multiplier,
                args.time_limit_seconds,
            )
        )
        print(f"DONE joint stress 2025-{month:02d}", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
    (RESULTS / f"{args.label}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(frame.to_string(index=False), flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=True), flush=True)
    if not summary["all_solver_runs_successful"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
