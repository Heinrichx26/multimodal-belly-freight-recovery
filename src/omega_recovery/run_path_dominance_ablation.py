"""Compare synthetic instances before and after exact path dominance pruning."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .synthetic import SyntheticDesign, generate_synthetic_instance


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_synthetic"


def solve_variant(instance, scenarios, *, target: float, time_limit: float):
    ef_started = time.perf_counter()
    extensive = solve_extensive_form(
        instance,
        scenarios,
        service_target=target,
        time_limit_seconds=time_limit,
    )
    ef_seconds = time.perf_counter() - ef_started
    bd_started = time.perf_counter()
    benders = solve_branch_and_benders_cut(
        instance,
        scenarios,
        service_target=target,
        time_limit_seconds=time_limit,
        max_iterations=160,
    )
    bd_seconds = time.perf_counter() - bd_started
    minimum_recovery = min(extensive.scenario_recovery_rates.values(), default=0.0)
    return extensive, benders, ef_seconds, bd_seconds, minimum_recovery


def run_suite(
    designs: list[SyntheticDesign],
    *,
    label: str,
    target: float = 0.80,
    time_limit: float = 120.0,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for design in designs:
        pruned = generate_synthetic_instance(design, apply_dominance=True)
        raw = generate_synthetic_instance(design, apply_dominance=False)
        pruned_scenarios = generate_budget_scenarios(
            pruned,
            BudgetUncertainty(demand_budget=1.0, capacity_budget=1.0, max_scenarios=16, seed=design.seed),
        )
        raw_scenarios = generate_budget_scenarios(
            raw,
            BudgetUncertainty(demand_budget=1.0, capacity_budget=1.0, max_scenarios=16, seed=design.seed),
        )
        raw_ef, raw_bd, raw_ef_seconds, raw_bd_seconds, raw_recovery = solve_variant(
            raw, raw_scenarios, target=target, time_limit=time_limit
        )
        pruned_ef, pruned_bd, pruned_ef_seconds, pruned_bd_seconds, pruned_recovery = solve_variant(
            pruned, pruned_scenarios, target=target, time_limit=time_limit
        )
        objective_difference = abs(raw_ef.objective - pruned_ef.objective)
        agreement = bool(
            raw_ef.success
            and pruned_ef.success
            and raw_bd.success
            and pruned_bd.success
            and objective_difference <= 1e-6
        )
        usable = bool(
            agreement
            and raw_recovery >= target - 1e-6
            and pruned_recovery >= target - 1e-6
        )
        raw_path_count = len(raw.paths)
        pruned_path_count = len(pruned.paths)
        rows.append(
            {
                "family": design.family,
                "demand_count": design.demand_count,
                "seed": design.seed,
                "raw_paths": raw_path_count,
                "retained_paths": pruned_path_count,
                "path_reduction_percent": 100.0 * (raw_path_count - pruned_path_count) / raw_path_count,
                "raw_scenarios": len(raw_scenarios),
                "retained_scenarios": len(pruned_scenarios),
                "raw_extensive_objective": raw_ef.objective,
                "retained_extensive_objective": pruned_ef.objective,
                "objective_difference": objective_difference,
                "raw_extensive_seconds": raw_ef_seconds,
                "retained_extensive_seconds": pruned_ef_seconds,
                "raw_benders_seconds": raw_bd_seconds,
                "retained_benders_seconds": pruned_bd_seconds,
                "raw_benders_iterations": raw_bd.iterations,
                "retained_benders_iterations": pruned_bd.iterations,
                "raw_minimum_recovery_rate": raw_recovery,
                "retained_minimum_recovery_rate": pruned_recovery,
                "usable": usable,
                "solver": pruned_bd.solver,
                "solver_version": pruned_bd.solver_version,
            }
        )
        print(json.dumps(rows[-1], default=str), flush=True)

    output_stem = RESULTS / label
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with output_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "label": label,
        "instance_count": len(rows),
        "usable": bool(rows and all(row["usable"] for row in rows)),
        "checks": {
            "all_objectives_agree": all(row["objective_difference"] <= 1e-6 for row in rows),
            "all_service_targets_met": all(
                row["raw_minimum_recovery_rate"] >= target - 1e-6
                and row["retained_minimum_recovery_rate"] >= target - 1e-6
                for row in rows
            ),
            "dominance_reduces_or_preserves_path_count": all(
                row["retained_paths"] <= row["raw_paths"] for row in rows
            ),
        },
        "rows": rows,
    }
    output_stem.with_name(f"{output_stem.name}_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="path_dominance_smoke")
    parser.add_argument("--instances", type=int, default=None)
    parser.add_argument("--instances-per-count", type=int, default=3)
    parser.add_argument("--demand-count", type=int, default=None)
    parser.add_argument("--demand-counts", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--time-limit", type=float, default=120.0)
    args = parser.parse_args()
    families = ("hub-and-spoke", "grid", "transfer-rich")
    counts = [args.demand_count] if args.demand_count is not None else args.demand_counts
    family_count = args.instances if args.instances is not None else args.instances_per_count
    designs = [
        SyntheticDesign(
            family=family,
            demand_count=demand_count,
            horizon=8,
            seed=20260803 + 100 * count_index + family_index,
        )
        for count_index, demand_count in enumerate(counts)
        for family_index, family in enumerate(families[:family_count])
    ]
    summary = run_suite(designs, label=args.label, time_limit=args.time_limit)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    if not summary["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
