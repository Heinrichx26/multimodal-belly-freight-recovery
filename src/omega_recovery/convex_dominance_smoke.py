"""Smoke test for convex-combination path dominance and cut-bound reduction."""

from __future__ import annotations

import json
from pathlib import Path

from .dominance import apply_convex_dominance
from .extensive import solve_extensive_form
from .service_envelope import dual_cut_count_bound
from .types import (
    Demand,
    NetworkInstance,
    Path as RecoveryPath,
    Resource,
    Scenario,
    TimeArc,
    TimeNode,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "omega_smoke" / "convex_dominance_smoke.json"


def _witness_instance() -> NetworkInstance:
    origin = TimeNode("O", 0)
    destination = TimeNode("D", 1)
    arcs = (
        TimeArc("mix", origin, destination, "mixed", 5.0, {"A": 0.5, "B": 0.5}),
        TimeArc("a", origin, destination, "mode-a", 4.0, {"A": 0.0, "B": 1.0}),
        TimeArc("b", origin, destination, "mode-b", 4.0, {"A": 1.0, "B": 0.0}),
    )
    demands = (Demand("d0", "O", "D", 0, 1, 10.0),)
    resources = (
        Resource("A", 10.0, protectable=False),
        Resource("B", 10.0, protectable=False),
    )
    paths = (
        RecoveryPath("p_mix", "d0", ("mix",), 0, 1, 5.0, {"A": 0.5, "B": 0.5}, ("mixed",)),
        RecoveryPath("p_a", "d0", ("a",), 0, 1, 4.0, {"A": 0.0, "B": 1.0}, ("mode-a",)),
        RecoveryPath("p_b", "d0", ("b",), 0, 1, 4.0, {"A": 1.0, "B": 0.0}, ("mode-b",)),
    )
    return NetworkInstance(
        nodes=(origin, destination),
        arcs=arcs,
        demands=demands,
        resources=resources,
        paths=paths,
        name="convex_dominance_witness",
    )


def main() -> None:
    instance = _witness_instance()
    filtered_paths, certificates = apply_convex_dominance(instance.paths)
    filtered = NetworkInstance(
        nodes=instance.nodes,
        arcs=instance.arcs,
        demands=instance.demands,
        resources=instance.resources,
        paths=filtered_paths,
        name="convex_dominance_witness_filtered",
    )
    scenarios = (
        Scenario(
            "nominal",
            {"d0": 10.0},
            {"A": 10.0, "B": 10.0},
        ),
    )
    raw_solution = solve_extensive_form(instance, scenarios, service_target=0.80)
    filtered_solution = solve_extensive_form(filtered, scenarios, service_target=0.80)
    raw_bound = dual_cut_count_bound(instance, scenarios)
    filtered_bound = dual_cut_count_bound(filtered, scenarios)
    objective_difference = abs(raw_solution.objective - filtered_solution.objective)
    result = {
        "raw_path_count": len(instance.paths),
        "filtered_path_count": len(filtered.paths),
        "removed_path_ids": [certificate.dominated_path_id for certificate in certificates],
        "certificates": [
            {
                "dominated_path_id": certificate.dominated_path_id,
                "weights": certificate.weights,
                "aggregate_cost": certificate.aggregate_cost,
                "aggregate_resource_use": certificate.aggregate_resource_use,
            }
            for certificate in certificates
        ],
        "raw_objective": raw_solution.objective,
        "filtered_objective": filtered_solution.objective,
        "objective_difference": objective_difference,
        "raw_dual_cut_bound": raw_bound,
        "filtered_dual_cut_bound": filtered_bound,
        "solver": filtered_solution.solver,
        "usable": bool(
            raw_solution.success
            and filtered_solution.success
            and len(filtered.paths) < len(instance.paths)
            and objective_difference <= 1e-8
            and filtered_bound < raw_bound
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not result["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
