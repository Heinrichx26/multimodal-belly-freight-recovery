"""Audit saved aviation episode results without running optimization."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"
DEFAULT_FILES = (
    RESULTS / "counterfactuals_jan2025_emissions_v2.json",
    RESULTS / "counterfactuals_feb2025_emissions.json",
)


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return abs(left - right) <= tolerance


def audit_file(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    budgets = sorted(
        (
            float(row["demand_budget"]),
            float(row["extensive_objective"]),
        )
        for row in rows[:3]
    )
    target_rows = sorted(
        (
            float(row["service_target"]),
            float(row["extensive_objective"]),
        )
        for row in rows[3:]
    )
    benders_rows = [row for row in rows if row["decomposition_checked"]]
    access = {row["access_setting"]: row for row in payload["access_rows"]}
    threshold = payload["capacity_threshold"]
    threshold_checks = threshold["checks"]
    upper = threshold_checks[0]
    lower = threshold_checks[-1]
    checks = {
        "payload_usable": bool(payload["usable"]),
        "all_primary_rows_usable": all(bool(row["usable"]) for row in rows),
        "all_primary_rows_meet_target": all(
            bool(row["meets_service_target"]) for row in rows
        ),
        "budget_cost_nondecreasing": all(
            right >= left - 1e-9
            for (_, left), (_, right) in zip(budgets, budgets[1:])
        ),
        "target_cost_nondecreasing": all(
            right >= left - 1e-9
            for (_, left), (_, right) in zip(target_rows, target_rows[1:])
        ),
        "benders_matches_extensive": all(
            bool(row["decomposition_success"])
            and math.isfinite(float(row["objective_difference"]))
            and close(float(row["objective_difference"]), 0.0)
            for row in benders_rows
        ),
        "all_access_rows_usable": all(bool(row["usable"]) for row in access.values()),
        "removing_belly_flights_is_no_cheaper": (
            access["without_belly_flights"]["extensive_objective"]
            >= access["all_access"]["extensive_objective"] - 1e-9
        ),
        "threshold_has_feasible_upper": bool(upper["meets_service_target"]),
        "threshold_has_infeasible_lower": not bool(lower["meets_service_target"]),
    }
    return {
        "file": display_path(path),
        "episode": payload["metadata"]["flight_date"],
        "origin": payload["metadata"]["origin"],
        "destination": payload["metadata"]["destination"],
        "checks": checks,
        "usable": bool(all(checks.values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, default=list(DEFAULT_FILES))
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "air_episode_audit.json",
    )
    args = parser.parse_args()
    reports = [audit_file(path) for path in args.files]
    report = {"usable": bool(reports and all(item["usable"] for item in reports)), "episodes": reports}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
