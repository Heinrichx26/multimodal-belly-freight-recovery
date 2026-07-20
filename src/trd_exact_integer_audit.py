from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_time_expanded_recovery"


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact integer audit for vehicle activation bounds")
    parser.add_argument("--events", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--label", default="exact_integer_audit_200")
    args = parser.parse_args()

    factors = base.read_epa_factors()
    road = model.road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = model.load_airports()
    config = model.ExperimentConfig()
    service, _ = base.read_t100_service(
        2024,
        12,
        grid,
        passenger_mass_lb=config.passenger_mass_lb,
        capacity_availability=config.residual_capacity_fraction,
    )
    current, candidates = base.load_schedule_window(2025, 1)
    population = model.build_events(current, service)
    flights = model.build_recovery_flights(candidates, service)

    sample_size = min(args.events, len(population))
    events = population.sample(n=sample_size, random_state=args.seed).copy().reset_index(drop=True)
    events["event_id"] = np.arange(len(events), dtype=int)
    arcs, activations = model.build_arcs(
        events,
        flights,
        airports,
        deadline_hours=24,
        regime="coordinated_multimodal",
        config=config,
        road=road,
    )
    floor = 0.80 * float(events["demand_short_tons"].sum())
    relaxed = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=floor,
        maximize_recovery=False,
        integer_vehicles=False,
    )
    exact = model.solve(
        events,
        flights,
        arcs,
        activations,
        recovery_floor=floor,
        maximize_recovery=False,
        integer_vehicles=True,
    )
    relaxed_summary, _ = model.summarize_solution(
        relaxed,
        events,
        flights,
        arcs,
        activations,
        factors.aircraft_kgco2e_per_tonne_km,
        24,
        0.80,
        "coordinated_multimodal_relaxed",
        floor,
        True,
    )
    exact_summary, _ = model.summarize_solution(
        exact,
        events,
        flights,
        arcs,
        activations,
        factors.aircraft_kgco2e_per_tonne_km,
        24,
        0.80,
        "coordinated_multimodal_exact",
        floor,
        True,
    )
    payload = {
        "sample_events": sample_size,
        "seed": args.seed,
        "arcs": len(arcs),
        "vehicle_activation_variables": len(activations),
        "relaxed_solver_success": bool(relaxed is not None and relaxed.success),
        "exact_solver_success": bool(exact is not None and exact.success),
        "relaxed_objective_kgco2e": None if relaxed is None else float(relaxed.fun),
        "exact_objective_kgco2e": None if exact is None else float(exact.fun),
        "integer_gap_pct": (
            float(exact.fun / relaxed.fun - 1)
            if exact is not None and relaxed is not None and relaxed.fun > 0
            else None
        ),
        "relaxed_summary": relaxed_summary,
        "exact_summary": exact_summary,
    }
    output = RESULTS / f"{args.label}.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=True), flush=True)
    if not payload["relaxed_solver_success"] or not payload["exact_solver_success"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
