from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .paths import pareto_filter_paths
from .recourse import solve_max_recovery, solve_recourse
from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .types import Demand, NetworkInstance, Path as RecoveryPath, Resource, TimeArc, TimeNode


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_smoke"


def _small_instance(*, include_dominated: bool = True) -> NetworkInstance:
    nodes = (
        TimeNode("O", 0),
        TimeNode("O", 1),
        TimeNode("O", 2),
        TimeNode("D", 1),
        TimeNode("D", 2),
        TimeNode("D", 3),
    )
    arcs = (
        TimeArc("air_fast", TimeNode("O", 0), TimeNode("D", 1), "air", 1.0, {"air": 1.0}),
        TimeArc("air_slow", TimeNode("O", 0), TimeNode("D", 2), "air", 1.2, {"air": 1.0}),
        TimeArc("road", TimeNode("O", 0), TimeNode("D", 2), "road", 1.5, {"road": 1.0}),
        TimeArc("air_wait", TimeNode("O", 1), TimeNode("D", 2), "air", 1.0, {"air": 1.0}),
    )
    demands = tuple(
        Demand(f"d{i}", "O", "D", 0, 3, 2.0, demand_deviation=0.5)
        for i in range(3)
    )
    resources = (
        Resource("air", 3.5, fixed_cost_per_unit=0.30, capacity_deviation=0.5),
        Resource("road", 3.5, fixed_cost_per_unit=0.60, capacity_deviation=0.5),
    )
    paths: list[Path] = []
    for demand in demands:
        paths.extend(
            [
                RecoveryPath(f"{demand.demand_id}:air_fast", demand.demand_id, ("air_fast",), 0, 1, 1.0, {"air": 1.0}, ("air",)),
                RecoveryPath(f"{demand.demand_id}:road", demand.demand_id, ("road",), 0, 2, 1.5, {"road": 1.0}, ("road",)),
            ]
        )
        if include_dominated:
            paths.append(
                RecoveryPath(
                    f"{demand.demand_id}:air_slow",
                    demand.demand_id,
                    ("air_slow",),
                    0,
                    2,
                    1.2,
                    {"air": 1.0},
                    ("air",),
                )
            )
    return NetworkInstance(
        nodes=nodes,
        arcs=arcs,
        demands=demands,
        resources=resources,
        paths=tuple(paths),
        name="smoke_small",
    )


def _brute_force(instance: NetworkInstance, scenarios, service_target: float) -> float:
    best = float("inf")
    for units_tuple in itertools.product((0.0, 1.0), repeat=len(instance.resources)):
        units = {
            resource.resource_id: units_tuple[index]
            for index, resource in enumerate(instance.resources)
        }
        reservations = {
            resource.resource_id: resource.nominal_capacity * units[resource.resource_id]
            for resource in instance.resources
        }
        recourse_values = []
        feasible = True
        for scenario in scenarios:
            solution = solve_recourse(instance, scenario, units, reservations, service_target)
            if not solution.feasible:
                feasible = False
                break
            recourse_values.append(solution.objective)
        if not feasible:
            continue
        stage = sum(
            resource.fixed_cost_per_unit * units[resource.resource_id]
            for resource in instance.resources
        )
        best = min(best, stage + max(recourse_values))
    return best


def _assert_close(left: float, right: float, message: str) -> None:
    if not np.isfinite(left) or not np.isfinite(right) or abs(left - right) > 1e-6:
        raise AssertionError(f"{message}: {left} versus {right}")


def run_smoke() -> dict[str, object]:
    full = _small_instance(include_dominated=True)
    pruned_paths = pareto_filter_paths(full.paths)
    pruned = NetworkInstance(
        nodes=full.nodes,
        arcs=full.arcs,
        demands=full.demands,
        resources=full.resources,
        paths=pruned_paths,
        name="smoke_small_pruned",
    )
    scenarios = generate_budget_scenarios(
        pruned,
        BudgetUncertainty(demand_budget=1.0, capacity_budget=1.0, max_scenarios=64, seed=7),
    )
    target = 0.80
    brute = _brute_force(pruned, scenarios, target)
    extensive = solve_extensive_form(pruned, scenarios, service_target=target, time_limit_seconds=60)
    benders = solve_branch_and_benders_cut(
        pruned,
        scenarios,
        service_target=target,
        time_limit_seconds=60,
        max_iterations=100,
    )
    _assert_close(brute, extensive.objective, "brute force and extensive form disagree")
    _assert_close(extensive.objective, benders.objective, "extensive form and Benders disagree")
    if not extensive.success or not benders.success:
        raise AssertionError("Exactness smoke did not return successful solutions")

    with_dominated = solve_extensive_form(full, scenarios, service_target=target, time_limit_seconds=60)
    _assert_close(with_dominated.objective, extensive.objective, "dominance pruning changed the optimum")

    target_low = solve_extensive_form(pruned, scenarios, service_target=0.70, time_limit_seconds=60)
    _assert_close_or_raise = target_low.objective <= extensive.objective + 1e-6
    if not _assert_close_or_raise:
        raise AssertionError("Increasing the recovery target reduced the robust objective")

    # A relaxed deadline adds the later air path to a copy of the candidate set.
    short_paths = tuple(path for path in pruned.paths if path.arrival_time <= 1 or "road" in path.path_id)
    short = NetworkInstance(pruned.nodes, pruned.arcs, pruned.demands, pruned.resources, short_paths, "short")
    short_scenario = scenarios[0]
    short_max = solve_max_recovery(
        short,
        short_scenario,
        {resource.resource_id: 1.0 for resource in short.resources},
        {resource.resource_id: resource.nominal_capacity for resource in short.resources},
        target,
    ).maximum_recovery
    long_max = solve_max_recovery(
        pruned,
        short_scenario,
        {resource.resource_id: 1.0 for resource in pruned.resources},
        {resource.resource_id: resource.nominal_capacity for resource in pruned.resources},
        target,
    ).maximum_recovery
    if long_max is None or short_max is None or long_max + 1e-7 < short_max:
        raise AssertionError("Deadline expansion reduced maximum recovery")

    nominal_scenarios = generate_budget_scenarios(
        pruned,
        BudgetUncertainty(demand_budget=0.0, capacity_budget=0.0, max_scenarios=4, seed=7),
    )
    budget_scenarios = generate_budget_scenarios(
        pruned,
        BudgetUncertainty(demand_budget=1.0, capacity_budget=1.0, max_scenarios=64, seed=7),
    )
    nominal_solution = solve_extensive_form(pruned, nominal_scenarios, service_target=target, time_limit_seconds=60)
    budget_solution = solve_extensive_form(pruned, budget_scenarios, service_target=target, time_limit_seconds=60)
    if budget_solution.objective + 1e-6 < nominal_solution.objective:
        raise AssertionError("Increasing the uncertainty budget reduced worst-case cost")

    payload = {
        "usable": True,
        "instance": {"demands": len(pruned.demands), "paths": len(pruned.paths), "resources": len(pruned.resources)},
        "scenario_count": len(scenarios),
        "brute_force_objective": brute,
        "extensive_objective": extensive.objective,
        "benders_objective": benders.objective,
        "benders_iterations": benders.iterations,
        "benders_feasibility_cuts": benders.feasibility_cut_count,
        "benders_optimality_cuts": benders.optimality_cut_count,
        "solver": benders.solver,
        "solver_version": benders.solver_version,
        "dominance_pruned_path_count": len(pruned.paths),
        "full_path_count": len(full.paths),
        "short_deadline_max_recovery": short_max,
        "long_deadline_max_recovery": long_max,
        "nominal_budget_objective": nominal_solution.objective,
        "expanded_budget_objective": budget_solution.objective,
        "checks": {
            "exactness": True,
            "dominance": True,
            "target_monotonicity": True,
            "deadline_monotonicity": True,
            "budget_monotonicity": True,
        },
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Omega recovery model smoke gate")
    parser.add_argument("--label", default="smoke1")
    args = parser.parse_args()
    payload = run_smoke()
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"{args.label}_screening.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
