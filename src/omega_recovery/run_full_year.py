"""Run the data-backed aviation episode experiment for a calendar year.

The experiment reads the monthly BTS archives, constructs one reproducible
disruption episode per month, and solves the same robust model for every
episode.  It writes intermediate rows after each month so a long run can be
audited without rerunning completed months.  Plotting is intentionally kept
outside this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .air_case import build_air_episode
from .benders import solve_branch_and_benders_cut
from .extensive import solve_extensive_form
from .scenarios import BudgetUncertainty, generate_budget_scenarios


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"


def _finite(value: float | int | None) -> float | int | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _write_rows(rows: list[dict[str, object]], output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    output_stem.with_suffix(".json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8"
    )
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with output_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _solve_capacity_threshold(
    instance,
    *,
    demand_budget: float,
    capacity_budget: float,
    service_target: float,
    max_scenarios: int,
    time_limit_seconds: float,
    max_iterations: int = 7,
) -> dict[str, object]:
    """Find the first feasible residual-capacity factor by monotone bisection."""

    from dataclasses import replace

    def check(factor: float) -> tuple[bool, float, float, int]:
        scaled_resources = tuple(
            replace(
                resource,
                nominal_capacity=resource.nominal_capacity * factor,
                capacity_deviation=resource.capacity_deviation * factor,
            )
            for resource in instance.resources
        )
        scaled = type(instance)(
            nodes=instance.nodes,
            arcs=instance.arcs,
            demands=instance.demands,
            resources=scaled_resources,
            paths=instance.paths,
            name=f"{instance.name}_threshold_{factor:.7f}",
        )
        scenarios = generate_budget_scenarios(
            scaled,
            BudgetUncertainty(
                demand_budget=demand_budget,
                capacity_budget=capacity_budget,
                max_scenarios=max_scenarios,
                seed=20260803,
            ),
        )
        solution = solve_extensive_form(
            scaled,
            scenarios,
            service_target=service_target,
            time_limit_seconds=time_limit_seconds,
        )
        minimum_recovery = min(solution.scenario_recovery_rates.values(), default=0.0)
        feasible = bool(
            solution.success and minimum_recovery >= service_target - 1e-6
        )
        return feasible, float(solution.objective), float(minimum_recovery), len(scenarios)

    lower = 1e-4
    upper = 1.0
    checks: list[dict[str, object]] = []
    feasible, objective, recovery, scenario_count = check(upper)
    checks.append(
        {
            "capacity_factor": upper,
            "feasible": feasible,
            "objective": _finite(objective),
            "minimum_recovery_rate": recovery,
            "scenario_count": scenario_count,
        }
    )
    if not feasible:
        return {
            "defined": False,
            "threshold": None,
            "lower_infeasible_bound": None,
            "upper_feasible_bound": None,
            "checks": checks,
        }

    for _ in range(max_iterations):
        middle = (lower + upper) / 2.0
        feasible, objective, recovery, scenario_count = check(middle)
        checks.append(
            {
                "capacity_factor": middle,
                "feasible": feasible,
                "objective": _finite(objective),
                "minimum_recovery_rate": recovery,
                "scenario_count": scenario_count,
            }
        )
        if feasible:
            upper = middle
        else:
            lower = middle
    return {
        "defined": True,
        "threshold": upper,
        "lower_infeasible_bound": lower,
        "upper_feasible_bound": upper,
        "checks": checks,
    }


def run_month(
    year: int,
    month: int,
    *,
    demand_budget: float,
    capacity_budget: float,
    service_target: float,
    max_scenarios: int,
    time_limit_seconds: float,
    include_threshold: bool,
    threshold_iterations: int,
) -> dict[str, object]:
    started = time.perf_counter()
    try:
        instance, metadata = build_air_episode(
            year=year,
            month=month,
            deadline_hours=24,
            maximum_demands=4,
            maximum_candidate_flights=18,
        )
        scenarios = generate_budget_scenarios(
            instance,
            BudgetUncertainty(
                demand_budget=demand_budget,
                capacity_budget=capacity_budget,
                max_scenarios=max_scenarios,
                seed=20260803,
            ),
        )
        ef_started = time.perf_counter()
        extensive = solve_extensive_form(
            instance,
            scenarios,
            service_target=service_target,
            time_limit_seconds=time_limit_seconds,
        )
        extensive_seconds = time.perf_counter() - ef_started
        bd_started = time.perf_counter()
        benders = solve_branch_and_benders_cut(
            instance,
            scenarios,
            service_target=service_target,
            time_limit_seconds=time_limit_seconds,
            max_iterations=160,
        )
        benders_seconds = time.perf_counter() - bd_started

        minimum_recovery = min(extensive.scenario_recovery_rates.values(), default=0.0)
        maximum_recovery = max(extensive.scenario_recovery_rates.values(), default=0.0)
        mean_recovery = float(
            np.mean(list(extensive.scenario_recovery_rates.values()))
            if extensive.scenario_recovery_rates
            else 0.0
        )
        mean_scenario_cost = float(
            np.mean(list(extensive.scenario_costs.values()))
            if extensive.scenario_costs
            else float("inf")
        )
        objective_difference = abs(extensive.objective - benders.objective)
        agreement = bool(
            extensive.success
            and benders.success
            and np.isfinite(extensive.objective)
            and np.isfinite(benders.objective)
            and objective_difference <= 1e-6
        )
        service_ok = bool(
            extensive.success and minimum_recovery >= service_target - 1e-6
        )
        threshold = None
        if include_threshold and service_ok:
            threshold = _solve_capacity_threshold(
                instance,
                demand_budget=demand_budget,
                capacity_budget=capacity_budget,
                service_target=service_target,
                max_scenarios=max_scenarios,
                time_limit_seconds=time_limit_seconds,
                max_iterations=threshold_iterations,
            )
        row: dict[str, object] = {
            "year": year,
            "month": month,
            "usable": bool(agreement and service_ok),
            "failure_reason": "" if agreement and service_ok else "solver, agreement, or service check failed",
            "flight_date": metadata.flight_date,
            "origin": metadata.origin,
            "destination": metadata.destination,
            "disrupted_carrier": metadata.disrupted_carrier,
            "cancelled_flights": metadata.cancelled_flights,
            "demand_short_tons": metadata.demand_short_tons,
            "candidate_flights": metadata.candidate_flights,
            "nodes": len(instance.nodes),
            "arcs": len(instance.arcs),
            "demands": len(instance.demands),
            "resources": len(instance.resources),
            "paths": len(instance.paths),
            "scenarios": len(scenarios),
            "service_target": service_target,
            "demand_budget": demand_budget,
            "capacity_budget": capacity_budget,
            "extensive_success": bool(extensive.success),
            "benders_success": bool(benders.success),
            "extensive_objective": _finite(extensive.objective),
            "benders_objective": _finite(benders.objective),
            "objective_difference": float(objective_difference),
            "minimum_recovery_rate": minimum_recovery,
            "mean_recovery_rate": mean_recovery,
            "maximum_recovery_rate": maximum_recovery,
            "mean_scenario_cost": _finite(mean_scenario_cost),
            "worst_minus_mean_cost": _finite(extensive.objective - mean_scenario_cost),
            "extensive_seconds": extensive_seconds,
            "benders_seconds": benders_seconds,
            "benders_iterations": benders.iterations,
            "feasibility_cuts": benders.feasibility_cut_count,
            "optimality_cuts": benders.optimality_cut_count,
            "solver": benders.solver,
            "solver_version": benders.solver_version,
            "capacity_threshold": None if threshold is None else threshold["threshold"],
            "capacity_threshold_lower": None if threshold is None else threshold["lower_infeasible_bound"],
            "capacity_threshold_upper": None if threshold is None else threshold["upper_feasible_bound"],
            "threshold_check_count": 0 if threshold is None else len(threshold["checks"]),
            "elapsed_seconds": time.perf_counter() - started,
        }
        return row
    except Exception as error:  # Preserve the month-level failure for audit.
        return {
            "year": year,
            "month": month,
            "usable": False,
            "failure_reason": f"{type(error).__name__}: {error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def run_full_year(
    *,
    year: int = 2025,
    months: tuple[int, ...] = tuple(range(1, 13)),
    label: str = "full_year_2025",
    demand_budget: float = 1.0,
    capacity_budget: float = 1.0,
    service_target: float = 0.80,
    max_scenarios: int = 256,
    time_limit_seconds: float = 120.0,
    include_threshold: bool = True,
    threshold_iterations: int = 7,
) -> dict[str, object]:
    output_stem = RESULTS / label
    rows: list[dict[str, object]] = []
    for month in months:
        row = run_month(
            year,
            month,
            demand_budget=demand_budget,
            capacity_budget=capacity_budget,
            service_target=service_target,
            max_scenarios=max_scenarios,
            time_limit_seconds=time_limit_seconds,
            include_threshold=include_threshold,
            threshold_iterations=threshold_iterations,
        )
        rows.append(row)
        _write_rows(rows, output_stem)
        print(json.dumps(row, ensure_ascii=True, default=str), flush=True)

    usable_rows = [row for row in rows if row.get("usable")]
    summary = {
        "label": label,
        "year": year,
        "months_requested": list(months),
        "month_count": len(rows),
        "usable_month_count": len(usable_rows),
        "usable": len(rows) == len(months) and len(usable_rows) == len(months),
        "checks": {
            "all_months_have_episode": all("flight_date" in row for row in rows),
            "all_extensive_and_benders_successful": all(
                bool(row.get("extensive_success")) and bool(row.get("benders_success"))
                for row in rows
            ),
            "all_objectives_agree": all(
                row.get("objective_difference", float("inf")) <= 1e-6 for row in rows
            ),
            "all_service_targets_met": all(
                row.get("minimum_recovery_rate", 0.0) >= service_target - 1e-6
                for row in rows
            ),
            "all_solver_records_open": all(
                str(row.get("solver", "")).startswith("HiGHS") for row in rows
            ),
            "all_thresholds_defined": all(
                row.get("capacity_threshold") is not None for row in rows
            ) if include_threshold else None,
        },
        "rows": rows,
    }
    output_stem.with_name(f"{output_stem.name}_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-year open-solver aviation recovery experiment")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--label", default="full_year_2025")
    parser.add_argument("--months", nargs="+", type=int, default=list(range(1, 13)))
    parser.add_argument("--max-scenarios", type=int, default=256)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--no-threshold", action="store_true")
    parser.add_argument("--threshold-iterations", type=int, default=7)
    args = parser.parse_args()
    summary = run_full_year(
        year=args.year,
        months=tuple(args.months),
        label=args.label,
        max_scenarios=args.max_scenarios,
        time_limit_seconds=args.time_limit,
        include_threshold=not args.no_threshold,
        threshold_iterations=args.threshold_iterations,
    )
    print(json.dumps(summary, indent=2, default=str), flush=True)
    if not summary["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
