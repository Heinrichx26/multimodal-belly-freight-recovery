"""Audit the recovery frontier against T-100 aircraft-type capacity mixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_aircraft_type_capacity_audit"


def solve_case(
    month: int,
    aircraft_type_capacity_quantile: float | None,
    event_limit: int | None,
    time_limit_seconds: float,
) -> tuple[dict[str, object], pd.DataFrame]:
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
        aircraft_type_capacity_quantile=aircraft_type_capacity_quantile,
    )
    current, candidates = base.load_schedule_window(2025, month)
    events = model.build_events(current, service)
    if event_limit is not None and len(events) > event_limit:
        weights = np.sqrt(events["demand_short_tons"].clip(lower=1e-8))
        events = events.sample(
            event_limit,
            weights=weights,
            random_state=20260716,
        ).copy()
        events = events.reset_index(drop=True)
        events["event_id"] = np.arange(len(events), dtype=int)
    flights = model.build_recovery_flights(candidates, service)
    arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        deadline_hours=24,
        regime="coordinated_multimodal",
        config=config,
        road=road,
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
    maximum_recovery = (
        0.0
        if maximum_result is None or maximum_result.x is None
        else float(np.maximum(maximum_result.x[: len(arcs)], 0.0).sum())
    )
    demand = float(events["demand_short_tons"].sum())
    target = 0.80 * demand
    target_feasible = maximum_recovery >= target - 1e-7
    result = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=target if target_feasible else max(0.0, maximum_recovery - 1e-6),
        maximize_recovery=False,
        integer_vehicles=True,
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
        24,
        0.80,
        "coordinated_multimodal",
        maximum_recovery,
        target_feasible,
        integer_vehicles=True,
    )
    summary.update(
        {
            "year": 2025,
            "month": month,
            "capacity_specification": (
                "route_average" if aircraft_type_capacity_quantile is None else "aircraft_type_quantile"
            ),
            "aircraft_type_capacity_quantile": aircraft_type_capacity_quantile,
            "event_limit": event_limit,
            "aircraft_type_coverage": float((service["aircraft_type_count"] > 0).mean())
            if "aircraft_type_count" in service
            else np.nan,
            "aircraft_type_count_median": float(service["aircraft_type_count"].median())
            if "aircraft_type_count" in service
            else np.nan,
            "type_capacity_to_route_average_median": float(
                (
                    service["type_aware_residual_payload_lb"]
                    / service["route_average_residual_payload_lb"].replace(0.0, np.nan)
                ).median()
            )
            if "type_aware_residual_payload_lb" in service
            else np.nan,
            "type_capacity_to_route_average_mean": float(
                (
                    service["type_aware_residual_payload_lb"]
                    / service["route_average_residual_payload_lb"].replace(0.0, np.nan)
                ).mean()
            )
            if "type_aware_residual_payload_lb" in service
            else np.nan,
            "type_capacity_changed_share": float(
                (
                    np.abs(
                        service["type_aware_residual_payload_lb"]
                        - service["route_average_residual_payload_lb"]
                    )
                    > 1e-6
                ).mean()
            )
            if "type_aware_residual_payload_lb" in service
            else np.nan,
            "arcs": int(len(arcs)),
            "activation_variables": int(len(activations)),
            "maximum_solver_success": bool(maximum_result is not None and maximum_result.success),
        }
    )
    return summary, service


def run_smoke(event_limit: int, time_limit_seconds: float) -> dict[str, object]:
    baseline, _ = solve_case(1, None, event_limit, time_limit_seconds)
    type_aware, service = solve_case(1, 0.25, event_limit, time_limit_seconds)
    checks = {
        "baseline_solver_success": bool(baseline["solver_success"] and baseline["maximum_solver_success"]),
        "type_aware_solver_success": bool(type_aware["solver_success"] and type_aware["maximum_solver_success"]),
        "aircraft_type_coverage_complete": bool(type_aware["aircraft_type_coverage"] >= 0.95),
        "type_aware_capacity_changes": bool(
            np.isfinite(type_aware["type_capacity_changed_share"])
            and type_aware["type_capacity_changed_share"] > 0.01
            and (
                abs(
                    type_aware["maximum_recovery_rate"]
                    - baseline["maximum_recovery_rate"]
                )
                > 1e-5
                or abs(
                    type_aware["kgco2e_per_recovered_short_ton"]
                    - baseline["kgco2e_per_recovered_short_ton"]
                )
                > 1e-5
            )
        ),
        "finite_frontier_metrics": bool(
            np.isfinite(type_aware["maximum_recovery_rate"])
            and np.isfinite(type_aware["kgco2e_per_recovered_short_ton"])
        ),
        "type_rows_nonempty": bool(len(service) > 0),
    }
    return {
        "usable": bool(all(checks.values())),
        "checks": checks,
        "baseline": baseline,
        "type_aware": type_aware,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aircraft-type capacity robustness audit")
    parser.add_argument("--months", default="1")
    parser.add_argument("--event-limit", type=int, default=250)
    parser.add_argument("--time-limit-seconds", type=float, default=180.0)
    parser.add_argument("--label", default="aircraft_type_audit")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--type-only", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        payload = run_smoke(args.event_limit, args.time_limit_seconds)
        output = RESULTS / f"{args.label}_smoke.json"
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=True), flush=True)
        if not payload["usable"]:
            raise SystemExit(2)
        return

    months = base.parse_months(args.months)
    rows: list[dict[str, object]] = []
    for month in months:
        print(f"START aircraft-type audit 2025-{month:02d}", flush=True)
        baseline = None if args.type_only else solve_case(
            month, None, None, args.time_limit_seconds
        )[0]
        type_aware, _ = solve_case(month, 0.25, None, args.time_limit_seconds)
        if baseline is not None:
            rows.append(baseline)
        rows.append(type_aware)
        print(f"DONE aircraft-type audit 2025-{month:02d}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
    comparison = frame.pivot(
        index="month", columns="capacity_specification", values="maximum_recovery_rate"
    ).reset_index()
    comparison.to_csv(RESULTS / f"{args.label}_maximum_recovery_comparison.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
