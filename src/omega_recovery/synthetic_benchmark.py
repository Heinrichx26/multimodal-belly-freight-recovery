from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path as FilePath

import numpy as np

from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .synthetic import SyntheticDesign, generate_synthetic_instance


ROOT = FilePath(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_synthetic"


def run_suite(label: str, designs: list[SyntheticDesign], *, time_limit: float = 120.0) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    all_usable = True
    for design in designs:
        instance = generate_synthetic_instance(design)
        scenarios = generate_budget_scenarios(
            instance,
            BudgetUncertainty(
                demand_budget=1.0,
                capacity_budget=1.0,
                max_scenarios=16,
                seed=design.seed,
            ),
        )
        target = 0.80
        ef_started = time.perf_counter()
        extensive = solve_extensive_form(
            instance,
            scenarios,
            service_target=target,
            time_limit_seconds=time_limit,
        )
        ef_elapsed = time.perf_counter() - ef_started
        bd_started = time.perf_counter()
        benders = solve_branch_and_benders_cut(
            instance,
            scenarios,
            service_target=target,
            time_limit_seconds=time_limit,
            max_iterations=120,
        )
        bd_elapsed = time.perf_counter() - bd_started
        agreement = bool(
            extensive.success
            and benders.success
            and np.isfinite(extensive.objective)
            and np.isfinite(benders.objective)
            and abs(extensive.objective - benders.objective) <= 1e-6
        )
        usable = bool(agreement and min(extensive.scenario_recovery_rates.values()) >= target - 1e-6)
        all_usable = all_usable and usable
        rows.append(
            {
                "family": design.family,
                "demand_count": design.demand_count,
                "seed": design.seed,
                "nodes": len(instance.nodes),
                "arcs": len(instance.arcs),
                "paths": len(instance.paths),
                "resources": len(instance.resources),
                "scenarios": len(scenarios),
                "extensive_success": int(extensive.success),
                "benders_success": int(benders.success),
                "extensive_objective": extensive.objective,
                "benders_objective": benders.objective,
                "objective_difference": abs(extensive.objective - benders.objective),
                "extensive_seconds": ef_elapsed,
                "benders_seconds": bd_elapsed,
                "benders_iterations": benders.iterations,
                "feasibility_cuts": benders.feasibility_cut_count,
                "optimality_cuts": benders.optimality_cut_count,
                "solver": benders.solver,
                "solver_version": benders.solver_version,
                "minimum_recovery_rate": min(extensive.scenario_recovery_rates.values(), default=float("nan")),
                "usable": int(usable),
            }
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / f"{label}_instances.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "usable": all_usable,
        "instance_count": len(rows),
        "rows": rows,
        "checks": {
            "all_extensive_and_benders_successful": all(row["extensive_success"] and row["benders_success"] for row in rows),
            "all_objectives_agree": all(row["objective_difference"] <= 1e-6 for row in rows),
            "all_service_targets_met": all(row["minimum_recovery_rate"] >= 0.80 - 1e-6 for row in rows),
        },
    }
    (RESULTS / f"{label}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic exactness and scalability smoke benchmark")
    parser.add_argument("--label", default="smoke3")
    parser.add_argument("--instances", type=int, default=6)
    args = parser.parse_args()
    families = ("hub-and-spoke", "grid", "transfer-rich")
    designs = [
        SyntheticDesign(
            family=families[index % len(families)],
            demand_count=4 if index < 3 else 8,
            horizon=8,
            seed=20260803 + index,
        )
        for index in range(args.instances)
    ]
    summary = run_suite(args.label, designs)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
