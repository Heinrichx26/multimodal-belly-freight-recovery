"""Compare transparent recovery rules on the common time-feasible path set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base
import trd_time_expanded_recovery as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_operational_policy_benchmark"
POLICIES = ("air_first", "emission_greedy", "earliest_completion", "demand_priority")


def _activation_marginal_cost(
    activation_id: int | None,
    activation_used: dict[int, float],
    activation_payload: dict[int, float],
    activation_fixed: dict[int, float],
) -> float:
    if activation_id is None:
        return 0.0
    payload = activation_payload[activation_id]
    used = activation_used[activation_id]
    remainder = used % payload
    if used <= 1e-10 or remainder <= 1e-10:
        return activation_fixed[activation_id] / payload
    return 0.0


def allocate_policy(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    target: float,
    policy: str,
) -> dict[str, object]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    demand = float(events["demand_short_tons"].sum())
    required = target * demand
    flight_remaining = flights.set_index("flight_id")["usable_residual_tons"].astype(float).to_dict()
    activation_payload = (
        activations.set_index("activation_id")["payload_per_vehicle_short_tons"].astype(float).to_dict()
        if not activations.empty
        else {}
    )
    activation_fixed = (
        activations.set_index("activation_id")["fixed_kgco2e_per_vehicle"].astype(float).to_dict()
        if not activations.empty
        else {}
    )
    activation_max = (
        activations.set_index("activation_id")["max_vehicles"].astype(float).to_dict()
        if not activations.empty
        else {}
    )
    activation_used = {int(key): 0.0 for key in activation_payload}
    event_remaining = events.set_index("event_id")["demand_short_tons"].astype(float).to_dict()
    allocated = np.zeros(len(arcs), dtype=float)
    recovered = 0.0

    chronological = events.sort_values(["scheduled_departure", "event_id"])
    if policy == "demand_priority":
        ordered_events = events.sort_values(
            ["demand_short_tons", "scheduled_departure", "event_id"],
            ascending=[False, True, True],
        )
    else:
        ordered_events = chronological

    if policy == "air_first":
        stages = ("air", "ground")
    else:
        stages = ("all",)

    for stage in stages:
        for event_id in ordered_events["event_id"].astype(int):
            if recovered >= required - 1e-10:
                break
            remaining = event_remaining[int(event_id)]
            if remaining <= 1e-10:
                continue
            choices = arcs[arcs["event_id"] == int(event_id)].copy()
            if stage == "air":
                choices = choices[choices["mode"] == "direct_belly"]
            elif stage == "ground":
                choices = choices[choices["mode"] != "direct_belly"]
            if choices.empty:
                continue

            if policy == "earliest_completion":
                choices = choices.sort_values(["completion_time", "arc_id"])
            elif policy == "emission_greedy":
                priorities = []
                for row in choices.itertuples(index=False):
                    activation_id = None if pd.isna(row.activation_id) else int(row.activation_id)
                    priorities.append(
                        float(row.variable_kgco2e_per_short_ton)
                        + _activation_marginal_cost(
                            activation_id,
                            activation_used,
                            activation_payload,
                            activation_fixed,
                        )
                    )
                choices = choices.assign(policy_priority=priorities).sort_values(
                    ["policy_priority", "arc_id"]
                )
            elif policy == "demand_priority":
                choices = choices.sort_values(["completion_time", "arc_id"])
            else:
                choices = choices.sort_values(["completion_time", "arc_id"])

            for row in choices.itertuples(index=False):
                if remaining <= 1e-10 or recovered >= required - 1e-10:
                    break
                upper = min(
                    remaining,
                    float(row.capacity_short_tons),
                    required - recovered,
                )
                if pd.notna(row.flight_id):
                    flight_id = int(row.flight_id)
                    upper = min(upper, flight_remaining.get(flight_id, 0.0))
                activation_id = None if pd.isna(row.activation_id) else int(row.activation_id)
                if activation_id is not None:
                    payload = activation_payload[activation_id]
                    max_payload = payload * activation_max[activation_id]
                    upper = min(upper, max(0.0, max_payload - activation_used[activation_id]))
                    used = activation_used[activation_id]
                    remainder = used % payload
                    slot_remaining = payload if used <= 1e-10 else payload - remainder
                    if remainder <= 1e-10 and used > 1e-10:
                        slot_remaining = payload
                    upper = min(upper, max(0.0, slot_remaining))
                if upper <= 1e-10:
                    continue
                allocated[int(row.arc_id)] += upper
                recovered += upper
                remaining -= upper
                event_remaining[int(event_id)] = remaining
                if pd.notna(row.flight_id):
                    flight_remaining[int(row.flight_id)] -= upper
                if activation_id is not None:
                    activation_used[activation_id] += upper

    recovered = float(recovered)
    variable = float(np.dot(allocated, arcs["variable_kgco2e_per_short_ton"].to_numpy(float)))
    fixed = 0.0
    for activation_id, used in activation_used.items():
        if used > 1e-10:
            fixed += activation_fixed[activation_id] * np.ceil(
                used / activation_payload[activation_id]
            )
    emissions = variable + fixed
    used_arcs = arcs.assign(allocated_short_tons=allocated)
    mode_tons = used_arcs.groupby("mode")["allocated_short_tons"].sum().to_dict()
    return {
        "policy": policy,
        "recovered_short_tons": recovered,
        "recovery_rate": recovered / demand if demand else np.nan,
        "target_feasible": recovered >= required - 1e-7,
        "recovery_kgco2e": emissions,
        "kgco2e_per_recovered_short_ton": emissions / recovered if recovered else np.nan,
        "direct_belly_short_tons": float(mode_tons.get("direct_belly", 0.0)),
        "ground_involving_short_tons": float(
            recovered - mode_tons.get("direct_belly", 0.0)
        ),
    }


def prepare_month(month: int, event_limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    if event_limit is not None and len(events) > event_limit:
        weights = np.sqrt(events["demand_short_tons"].clip(lower=1e-8))
        events = events.sample(event_limit, weights=weights, random_state=20260716)
        events = events.reset_index(drop=True)
        events["event_id"] = np.arange(len(events), dtype=int)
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
    return events, flights, arcs, activations


def run_month(month: int, event_limit: int | None) -> pd.DataFrame:
    events, flights, arcs, activations = prepare_month(month, event_limit)
    rows = []
    for policy in POLICIES:
        result = allocate_policy(events, flights, arcs, activations, 0.80, policy)
        result.update(
            {
                "year": 2025,
                "month": month,
                "events": len(events),
                "demand_short_tons": float(events["demand_short_tons"].sum()),
                "arcs": len(arcs),
                "activation_variables": len(activations),
            }
        )
        rows.append(result)
    return pd.DataFrame(rows)


def add_optimized_reference(frame: pd.DataFrame) -> pd.DataFrame:
    primary_path = ROOT / "results" / "primary_summary" / "timeaware_monthly.csv"
    primary = pd.read_csv(primary_path)
    primary = primary.query(
        "deadline_hours == 24 and recovery_target == 0.8 and comparison == 'coordinated_multimodal'"
    )[["month", "recovery_kgco2e", "recovered_short_tons", "kgco2e_per_recovered_short_ton"]]
    primary = primary.rename(
        columns={
            "recovery_kgco2e": "optimized_recovery_kgco2e",
            "recovered_short_tons": "optimized_recovered_short_tons",
            "kgco2e_per_recovered_short_ton": "optimized_kgco2e_per_recovered_short_ton",
        }
    )
    return frame.merge(primary, on="month", how="left")


def smoke(event_limit: int) -> dict[str, object]:
    frame = run_month(1, event_limit)
    checks = {
        "all_policies_returned": bool(set(frame["policy"]) == set(POLICIES)),
        "finite_policy_metrics": bool(
            np.isfinite(frame["recovery_rate"]).all()
            and np.isfinite(frame["kgco2e_per_recovered_short_ton"]).all()
        ),
        "common_event_network": bool(frame["arcs"].nunique() == 1 and frame["activation_variables"].nunique() == 1),
        "policy_emissions_differ": bool(frame["kgco2e_per_recovered_short_ton"].nunique() > 1),
        "optimized_reference_available": bool(
            (ROOT / "results" / "trd_time_expanded_recovery" / "full_year_monthly_scenarios.csv").exists()
        ),
    }
    return {"usable": bool(all(checks.values())), "checks": checks, "results": frame.to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Operational recovery policy benchmark")
    parser.add_argument("--months", default="1")
    parser.add_argument("--event-limit", type=int, default=250)
    parser.add_argument("--full-year", action="store_true")
    parser.add_argument("--label", default="policy_benchmark")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        payload = smoke(args.event_limit)
        (RESULTS / f"{args.label}_smoke.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        print(json.dumps(payload, indent=2, ensure_ascii=True), flush=True)
        if not payload["usable"]:
            raise SystemExit(2)
        return

    months = list(range(1, 13)) if args.full_year else base.parse_months(args.months)
    frames = []
    for month in months:
        print(f"START policy benchmark 2025-{month:02d}", flush=True)
        frames.append(run_month(month, None))
        print(f"DONE policy benchmark 2025-{month:02d}", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    frame = add_optimized_reference(frame)
    frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
    summary = (
        frame.groupby("policy", as_index=False)
        .agg(
            months=("month", "nunique"),
            target_feasible_months=("target_feasible", "sum"),
            recovered_short_tons=("recovered_short_tons", "sum"),
            recovery_kgco2e=("recovery_kgco2e", "sum"),
            mean_monthly_intensity=("kgco2e_per_recovered_short_ton", "mean"),
        )
    )
    summary["weighted_kgco2e_per_recovered_short_ton"] = (
        summary["recovery_kgco2e"] / summary["recovered_short_tons"]
    )
    summary.to_csv(RESULTS / f"{args.label}_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
