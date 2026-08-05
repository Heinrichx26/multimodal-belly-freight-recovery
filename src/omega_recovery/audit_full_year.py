"""Audit a saved full-year aviation experiment without solving a model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_air_case"


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def audit(path: Path, *, expected_year: int, expected_months: tuple[int, ...]) -> dict[str, object]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    months = [int(row["month"]) for row in rows]
    target = number(rows[0], "service_target") if rows else 0.8
    checks = {
        "row_count_matches_requested_months": len(rows) == len(expected_months),
        "all_requested_months_present_once": sorted(months) == sorted(expected_months)
        and len(set(months)) == len(months),
        "all_years_match": all(int(row["year"]) == expected_year for row in rows),
        "all_rows_marked_usable": all(row.get("usable") == "True" for row in rows),
        "all_solver_statuses_successful": all(
            row.get("extensive_success") == "True" and row.get("benders_success") == "True"
            for row in rows
        ),
        "all_objectives_agree": all(
            math.isfinite(number(row, "objective_difference"))
            and number(row, "objective_difference") <= 1e-6
            for row in rows
        ),
        "all_scenario_service_floors_met": all(
            number(row, "minimum_recovery_rate") >= target - 1e-6 for row in rows
        ),
        "all_solver_records_open": all(
            row.get("solver", "").startswith("HiGHS") for row in rows
        ),
        "all_threshold_intervals_valid": all(
            0.0 < number(row, "capacity_threshold") <= 1.0
            and number(row, "capacity_threshold_lower")
            <= number(row, "capacity_threshold_upper")
            for row in rows
        ),
        "all_network_counts_positive": all(
            all(int(row[key]) > 0 for key in ("paths", "resources", "scenarios"))
            for row in rows
        ),
    }
    return {
        "file": display_path(path),
        "row_count": len(rows),
        "months": months,
        "checks": checks,
        "usable": bool(rows and all(checks.values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=RESULTS / "full_year_2025.csv",
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=RESULTS / "full_year_2025_audit.json")
    args = parser.parse_args()
    report = audit(args.input, expected_year=args.year, expected_months=tuple(range(1, 13)))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
