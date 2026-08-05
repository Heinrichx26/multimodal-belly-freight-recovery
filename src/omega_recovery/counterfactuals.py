from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path as FilePath

import numpy as np

from .air_case import build_air_episode
from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .types import NetworkInstance, Scenario


ROOT = FilePath(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"


def scale_capacity(instance: NetworkInstance, factor: float) -> NetworkInstance:
    if factor <= 0 or factor > 1:
        raise ValueError("Capacity factor must lie in (0, 1]")
    resources = tuple(
        replace(
            resource,
            nominal_capacity=resource.nominal_capacity * factor,
            capacity_deviation=resource.capacity_deviation * factor,
        )
        for resource in instance.resources
    )
    return NetworkInstance(
        nodes=instance.nodes,
        arcs=instance.arcs,
        demands=instance.demands,
        resources=resources,
        paths=instance.paths,
        name=f"{instance.name}_capacity_{factor:.4f}",
    )


def restrict_access(instance: NetworkInstance, resource_type: str) -> NetworkInstance:
    removed = {
        resource.resource_id
        for resource in instance.resources
        if resource.resource_type == resource_type
    }
    resources = tuple(
        resource for resource in instance.resources if resource.resource_id not in removed
    )
    arcs = tuple(
        arc
        for arc in instance.arcs
        if not any(resource_id in removed for resource_id in arc.resource_usage)
    )
    paths = tuple(
        path
        for path in instance.paths
        if not any(resource_id in removed for resource_id in path.resource_usage)
    )
    return NetworkInstance(
        nodes=instance.nodes,
        arcs=arcs,
        demands=instance.demands,
        resources=resources,
        paths=paths,
        name=f"{instance.name}_without_{resource_type}",
    )


def solve_case(
    instance: NetworkInstance,
    *,
    demand_budget: float,
    capacity_budget: float,
    service_target: float,
    capacity_factor: float = 1.0,
    verify_decomposition: bool = False,
    max_scenarios: int = 256,
    time_limit_seconds: float = 60.0,
    scenario_source: NetworkInstance | None = None,
) -> dict[str, object]:
    scaled = scale_capacity(instance, capacity_factor)
    scenario_base = scale_capacity(
        scenario_source,
        capacity_factor,
    ) if scenario_source is not None else scaled
    source_scenarios = generate_budget_scenarios(
        scenario_base,
        BudgetUncertainty(
            demand_budget=demand_budget,
            capacity_budget=capacity_budget,
            max_scenarios=max_scenarios,
            seed=20260803,
        ),
    )
    scenarios = tuple(
        Scenario(
            scenario_id=scenario.scenario_id,
            demand_values={
                demand_id: float(scenario.demand_values[demand_id])
                for demand_id in (item.demand_id for item in scaled.demands)
            },
            resource_capacities={
                resource.resource_id: float(
                    scenario.resource_capacities[resource.resource_id]
                )
                for resource in scaled.resources
            },
            probability=scenario.probability,
            source=scenario.source,
            metadata=scenario.metadata,
        )
        for scenario in source_scenarios
    )
    started = time.perf_counter()
    extensive = solve_extensive_form(
        scaled,
        scenarios,
        service_target=service_target,
        time_limit_seconds=time_limit_seconds,
    )
    extensive_seconds = time.perf_counter() - started
    minimum_recovery = min(extensive.scenario_recovery_rates.values(), default=0.0)
    row: dict[str, object] = {
        "instance": instance.name,
        "demand_budget": demand_budget,
        "capacity_budget": capacity_budget,
        "service_target": service_target,
        "capacity_factor": capacity_factor,
        "scenario_count": len(scenarios),
        "path_count": len(scaled.paths),
        "resource_count": len(scaled.resources),
        "extensive_success": bool(extensive.success),
        "extensive_objective": float(extensive.objective),
        "extensive_seconds": extensive_seconds,
        "minimum_recovery_rate": float(minimum_recovery),
        "meets_service_target": bool(
            extensive.success and minimum_recovery >= service_target - 1e-6
        ),
        "decomposition_checked": verify_decomposition,
        "decomposition_success": None,
        "decomposition_objective": None,
        "objective_difference": None,
        "decomposition_seconds": None,
        "usable": bool(
            extensive.success and minimum_recovery >= service_target - 1e-6
        ),
    }
    if verify_decomposition:
        started = time.perf_counter()
        benders = solve_branch_and_benders_cut(
            scaled,
            scenarios,
            service_target=service_target,
            time_limit_seconds=time_limit_seconds,
            max_iterations=160,
        )
        benders_seconds = time.perf_counter() - started
        difference = abs(extensive.objective - benders.objective)
        agreement = bool(
            extensive.success
            and benders.success
            and np.isfinite(extensive.objective)
            and np.isfinite(benders.objective)
            and difference <= 1e-6
        )
        row.update(
            {
                "decomposition_success": bool(benders.success),
                "decomposition_objective": float(benders.objective),
                "objective_difference": float(difference),
                "decomposition_seconds": benders_seconds,
                "decomposition_iterations": benders.iterations,
                "feasibility_cuts": benders.feasibility_cut_count,
                "optimality_cuts": benders.optimality_cut_count,
                "solver": benders.solver,
                "solver_version": benders.solver_version,
                "usable": bool(row["usable"] and agreement),
            }
        )
    return row


def find_capacity_threshold(
    instance: NetworkInstance,
    *,
    demand_budget: float,
    capacity_budget: float,
    service_target: float,
    max_iterations: int = 7,
    time_limit_seconds: float = 60.0,
) -> dict[str, object]:
    lower = 1e-4
    upper = 1.0
    checks: list[dict[str, object]] = []
    upper_row = solve_case(
        instance,
        demand_budget=demand_budget,
        capacity_budget=capacity_budget,
        service_target=service_target,
        capacity_factor=upper,
        max_scenarios=256,
        time_limit_seconds=time_limit_seconds,
    )
    checks.append(upper_row)
    if not upper_row["meets_service_target"]:
        return {
            "threshold_defined": False,
            "capacity_threshold": None,
            "checks": checks,
        }
    for _ in range(max_iterations):
        middle = (lower + upper) / 2.0
        row = solve_case(
            instance,
            demand_budget=demand_budget,
            capacity_budget=capacity_budget,
            service_target=service_target,
            capacity_factor=middle,
            max_scenarios=256,
            time_limit_seconds=time_limit_seconds,
        )
        checks.append(row)
        if row["meets_service_target"]:
            upper = middle
        else:
            lower = middle
    return {
        "threshold_defined": True,
        "capacity_threshold": upper,
        "lower_infeasible_bound": lower,
        "upper_feasible_bound": upper,
        "checks": checks,
    }


def run_counterfactuals(
    *,
    year: int = 2025,
    month: int = 1,
    label: str = "counterfactuals_jan2025",
    time_limit_seconds: float = 60.0,
    include_threshold: bool = True,
) -> dict[str, object]:
    instance, metadata = build_air_episode(
        year=year,
        month=month,
        deadline_hours=24,
        maximum_demands=4,
        maximum_candidate_flights=18,
    )
    rows: list[dict[str, object]] = []
    for budget in (0.0, 1.0, 2.0):
        rows.append(
            solve_case(
                instance,
                demand_budget=budget,
                capacity_budget=budget,
                service_target=0.80,
                verify_decomposition=(budget == 1.0),
                max_scenarios=256,
                time_limit_seconds=time_limit_seconds,
            )
        )
    for target in (0.60, 0.80, 0.90):
        rows.append(
            solve_case(
                instance,
                demand_budget=1.0,
                capacity_budget=1.0,
                service_target=target,
                verify_decomposition=False,
                max_scenarios=256,
                time_limit_seconds=time_limit_seconds,
            )
        )
    access_rows = []
    for name, restricted in (
        ("all_access", instance),
        ("without_ground_connection", restrict_access(instance, "ground_connection")),
        ("without_belly_flights", restrict_access(instance, "belly_flight")),
    ):
        row = solve_case(
            restricted,
            demand_budget=1.0,
            capacity_budget=1.0,
            service_target=0.80,
            verify_decomposition=False,
            max_scenarios=256,
            time_limit_seconds=time_limit_seconds,
            scenario_source=instance,
        )
        row["access_setting"] = name
        access_rows.append(row)
    threshold = None
    if include_threshold:
        threshold = find_capacity_threshold(
            instance,
            demand_budget=1.0,
            capacity_budget=1.0,
            service_target=0.80,
            max_iterations=7,
            time_limit_seconds=time_limit_seconds,
        )
    payload = {
        "usable": bool(
            rows
            and all(bool(row["usable"]) for row in rows if row["service_target"] <= 0.80)
            and any(bool(row["decomposition_checked"]) and bool(row["usable"]) for row in rows)
        ),
        "metadata": asdict(metadata),
        "instance": {
            "name": instance.name,
            "nodes": len(instance.nodes),
            "arcs": len(instance.arcs),
            "demands": len(instance.demands),
            "resources": len(instance.resources),
            "paths": len(instance.paths),
        },
        "rows": rows,
        "access_rows": access_rows,
        "capacity_threshold": threshold,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{label}.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    csv_rows = rows + access_rows
    if csv_rows:
        fields = sorted({key for row in csv_rows for key in row})
        with (RESULTS / f"{label}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(csv_rows)
    return payload


def run_smoke() -> dict[str, object]:
    instance, _ = build_air_episode(year=2025, month=1, deadline_hours=24)
    row = solve_case(
        instance,
        demand_budget=1.0,
        capacity_budget=1.0,
        service_target=0.80,
        verify_decomposition=True,
        max_scenarios=16,
        time_limit_seconds=60.0,
    )
    payload = {
        "usable": bool(row["usable"]),
        "row": row,
        "checks": {
            "extensive_success": bool(row["extensive_success"]),
            "decomposition_success": bool(row["decomposition_success"]),
            "objectives_agree": bool(
                row["objective_difference"] is not None
                and row["objective_difference"] <= 1e-6
            ),
            "service_target_met": bool(row["meets_service_target"]),
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "counterfactual_smoke.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-solver air-cargo counterfactual experiments")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--label", default="counterfactuals_jan2025")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=60.0)
    args = parser.parse_args()
    if args.mode == "smoke":
        payload = run_smoke()
    else:
        payload = run_counterfactuals(
            year=args.year,
            month=args.month,
            label=args.label,
            time_limit_seconds=args.time_limit,
        )
    print(json.dumps(payload, indent=2, default=str), flush=True)
    if not payload["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
