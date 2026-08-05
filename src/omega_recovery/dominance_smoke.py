"""Smoke test for convex-combination path dominance."""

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


def _witness_instance(paths: tuple[RecoveryPath, ...]) -> NetworkInstance:
    nodes = (TimeNode("O", 0), TimeNode("D", 1))
    arcs = (
        TimeArc(
            "mix",
            nodes[0],
            nodes[1],
            "mixed",
            5.0,
            {"resource_a": 0.5, "resource_b": 0.5},
        ),
        TimeArc(
            "a",
            nodes[0],
            nodes[1],
            "mode_a",
            4.0,
            {"resource_a": 0.0, "resource_b": 1.0},
        ),
        TimeArc(
            "b",
            nodes[0],
            nodes[1],
            "mode_b",
            4.0,
            {"resource_a": 1.0, "resource_b": 0.0},
        ),
    )
    return NetworkInstance(
        nodes=nodes,
        arcs=arcs,
        demands=(Demand("d0", "O", "D", 0, 1, 10.0),),
        resources=(
            Resource("resource_a", 10.0, protectable=False),
            Resource("resource_b", 10.0, protectable=False),
        ),
        paths=paths,
        name="convex_dominance_witness",
    )


def run_smoke() -> dict[str, object]:
    paths = (
        RecoveryPath(
            "d0:mix",
            "d0",
            ("mix",),
            0,
            1,
            5.0,
            {"resource_a": 0.5, "resource_b": 0.5},
        ),
        RecoveryPath(
            "d0:a",
            "d0",
            ("a",),
            0,
            1,
            4.0,
            {"resource_a": 0.0, "resource_b": 1.0},
        ),
        RecoveryPath(
            "d0:b",
            "d0",
            ("b",),
            0,
            1,
            4.0,
            {"resource_a": 1.0, "resource_b": 0.0},
        ),
    )
    full = _witness_instance(paths)
    filtered_paths, certificates = apply_convex_dominance(paths)
    filtered = _witness_instance(filtered_paths)
    scenario = Scenario(
        "nominal",
        demand_values={"d0": 10.0},
        resource_capacities={"resource_a": 10.0, "resource_b": 10.0},
    )
    full_solution = solve_extensive_form(
        full,
        (scenario,),
        service_target=0.8,
        time_limit_seconds=30.0,
    )
    filtered_solution = solve_extensive_form(
        filtered,
        (scenario,),
        service_target=0.8,
        time_limit_seconds=30.0,
    )
    certificate_ids = {certificate.dominated_path_id for certificate in certificates}
    full_bound = dual_cut_count_bound(full, (scenario,))
    filtered_bound = dual_cut_count_bound(filtered, (scenario,))
    usable = bool(
        len(filtered_paths) == 2
        and certificate_ids == {"d0:mix"}
        and full_solution.success
        and filtered_solution.success
        and abs(full_solution.objective - filtered_solution.objective) <= 1e-8
        and filtered_bound < full_bound
    )
    result = {
        "usable": usable,
        "raw_path_count": len(paths),
        "filtered_path_count": len(filtered_paths),
        "certificates": [
            {
                "dominated_path_id": certificate.dominated_path_id,
                "weights": certificate.weights,
                "aggregate_cost": certificate.aggregate_cost,
                "aggregate_resource_use": certificate.aggregate_resource_use,
            }
            for certificate in certificates
        ],
        "full_objective": full_solution.objective,
        "filtered_objective": filtered_solution.objective,
        "full_cut_bound": full_bound,
        "filtered_cut_bound": filtered_bound,
        "solver": filtered_solution.solver,
        "solver_version": filtered_solution.solver_version,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not usable:
        raise SystemExit(2)
    return result


if __name__ == "__main__":
    run_smoke()
