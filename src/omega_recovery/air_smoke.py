from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path as FilePath

import numpy as np

from .air_case import build_air_episode
from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .scenarios import BudgetUncertainty, generate_budget_scenarios


ROOT = FilePath(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"


def run_smoke(
    label: str = "smoke2",
    *,
    year: int = 2025,
    month: int = 1,
) -> dict[str, object]:
    instance, metadata = build_air_episode(year=year, month=month, deadline_hours=24)
    scenarios = generate_budget_scenarios(
        instance,
        BudgetUncertainty(demand_budget=1.0, capacity_budget=1.0, max_scenarios=16, seed=11),
    )
    target = 0.80
    extensive = solve_extensive_form(
        instance,
        scenarios,
        service_target=target,
        time_limit_seconds=120.0,
    )
    benders = solve_branch_and_benders_cut(
        instance,
        scenarios,
        service_target=target,
        time_limit_seconds=120.0,
        max_iterations=100,
    )
    objective_difference = abs(extensive.objective - benders.objective)
    minimum_recovery = min(extensive.scenario_recovery_rates.values(), default=0.0)
    checks = {
        "data_episode_has_multiple_demands": len(instance.demands) >= 2,
        "data_episode_has_air_and_or_ground_paths": len(instance.paths) >= 2,
        "extensive_form_successful": extensive.success,
        "benders_successful": benders.success,
        "objectives_agree": bool(objective_difference <= 1e-6),
        "all_scenarios_meet_service_target": bool(minimum_recovery >= target - 1e-6),
        "open_solver_recorded": benders.solver.startswith("HiGHS"),
    }
    payload = {
        "usable": bool(all(checks.values())),
        "metadata": asdict(metadata),
        "instance": {
            "nodes": len(instance.nodes),
            "arcs": len(instance.arcs),
            "demands": len(instance.demands),
            "resources": len(instance.resources),
            "paths": len(instance.paths),
            "scenario_count": len(scenarios),
        },
        "target": target,
        "extensive_objective": extensive.objective,
        "benders_objective": benders.objective,
        "objective_difference": objective_difference,
        "minimum_recovery_rate": minimum_recovery,
        "benders_iterations": benders.iterations,
        "benders_feasibility_cuts": benders.feasibility_cut_count,
        "benders_optimality_cuts": benders.optimality_cut_count,
        "solver": benders.solver,
        "solver_version": benders.solver_version,
        "checks": checks,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{label}_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / f"{label}_episode.json").write_text(
        json.dumps(
            {
                "metadata": asdict(metadata),
                "demands": [asdict(item) for item in instance.demands],
                "resources": [asdict(item) for item in instance.resources],
                "paths": [asdict(item) for item in instance.paths],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Data-backed aviation episode smoke gate")
    parser.add_argument("--label", default="smoke2")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--month", type=int, default=1)
    args = parser.parse_args()
    payload = run_smoke(args.label, year=args.year, month=args.month)
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
