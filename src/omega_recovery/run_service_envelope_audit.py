"""Run the full synthetic audit for the robust service envelope."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from .scenarios import BudgetUncertainty, generate_budget_scenarios
from .service_envelope import (
    activation_profile,
    dual_cut_count_bound,
    envelope_support_certificate,
    profile_audit,
    support_upper_bound,
)
from .synthetic import SyntheticDesign, generate_synthetic_instance
from .types import NetworkInstance


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "omega_synthetic"


TARGET_RESOURCE = {
    "hub-and-spoke": ("air:A:B", 0.0, None),
    "grid": ("express:N00:N12", 0.0, None),
    "transfer-rich": ("air:O1:H1", 1.0, 0.25),
}


def run_audit(
    *,
    label: str = "service_envelope_2025",
    demand_counts: tuple[int, ...] = (4, 8),
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for family_index, family in enumerate(TARGET_RESOURCE):
        resource_id, background_units, background_reservation_fraction = TARGET_RESOURCE[family]
        for count_index, demand_count in enumerate(demand_counts):
            design = SyntheticDesign(
                family=family,
                demand_count=demand_count,
                horizon=8,
                seed=20260803 + 100 * family_index + count_index,
            )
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
            profile = activation_profile(
                instance,
                scenarios,
                resource_id,
                unit_count=3,
                background_units=background_units,
                background_reservation_fraction=background_reservation_fraction,
            )
            audit = profile_audit(profile)
            selected = instance.resource_by_id[resource_id]
            if selected.max_units != 3:
                selected = replace(selected, max_units=3)
                profile_instance = NetworkInstance(
                    nodes=instance.nodes,
                    arcs=instance.arcs,
                    demands=instance.demands,
                    resources=tuple(
                        selected if resource.resource_id == resource_id else resource
                        for resource in instance.resources
                    ),
                    paths=instance.paths,
                    name=f"{instance.name}_support_{resource_id}",
                )
            else:
                profile_instance = instance
            def ray_point(k: int) -> tuple[dict[str, float], dict[str, float]]:
                units = {
                    resource.resource_id: (
                        float(k)
                        if resource.resource_id == resource_id
                        else (
                            resource.max_units
                            if background_units is None
                            else background_units
                        )
                    )
                    for resource in profile_instance.resources
                }
                reservations = {}
                for resource in profile_instance.resources:
                    if resource.resource_id == resource_id:
                        reservations[resource.resource_id] = (
                            resource.nominal_capacity * float(k)
                        )
                    elif background_reservation_fraction is None:
                        reservations[resource.resource_id] = (
                            resource.nominal_capacity * units[resource.resource_id]
                        )
                    else:
                        reservations[resource.resource_id] = (
                            resource.nominal_capacity * background_reservation_fraction
                        )
                return units, reservations

            start_units, start_reservations = ray_point(0)
            support = envelope_support_certificate(
                profile_instance,
                scenarios,
                start_units,
                start_reservations,
                {resource_id: 1.0},
                {resource_id: selected.nominal_capacity},
            )
            support_bound = support_upper_bound(support, 3.0)
            ray_support_slopes = []
            zero_slope_checks = []
            for k in range(3):
                units_k, reservations_k = ray_point(k)
                certificate_k = envelope_support_certificate(
                    profile_instance,
                    scenarios,
                    units_k,
                    reservations_k,
                    {resource_id: 1.0},
                    {resource_id: selected.nominal_capacity},
                )
                slope_k = certificate_k.normalized_directional_slope
                ray_support_slopes.append(slope_k)
                if abs(slope_k) <= 1e-7:
                    zero_slope_checks.append(
                        all(
                            abs(profile[index] - profile[k]) <= 1e-7
                            for index in range(k, len(profile))
                        )
                    )
            rows.append(
                {
                    "family": family,
                    "demand_count": demand_count,
                    "resource_id": resource_id,
                    "background_units": background_units,
                    "background_reservation_fraction": background_reservation_fraction,
                    "scenario_count": len(scenarios),
                    "profile": json.dumps(profile),
                    "first_differences": json.dumps(audit["first_differences"]),
                    "initial_service_rate": profile[0],
                    "final_service_rate": profile[-1],
                    "minimum_first_difference": min(audit["first_differences"]),
                    "maximum_first_difference": max(audit["first_differences"]),
                    "support_scenario_id": support.scenario_id,
                    "support_normalized_slope": support.normalized_directional_slope,
                    "support_upper_bound_at_3": support_bound,
                    "support_bound_valid": profile[-1] <= support_bound + 1e-7,
                    "ray_support_slopes": json.dumps(ray_support_slopes),
                    "zero_slope_certificate_count": len(zero_slope_checks),
                    "zero_slope_certificates_valid": all(zero_slope_checks),
                    "monotone": audit["monotone"],
                    "discrete_concave": audit["discrete_concave"],
                    "cut_count_bound": dual_cut_count_bound(instance, scenarios),
                    "usable": audit["usable"],
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    summary = {
        "label": label,
        "instance_count": len(rows),
        "usable": bool(
            rows
            and all(row["usable"] and row["support_bound_valid"] for row in rows)
        ),
        "checks": {
            "all_profiles_monotone": all(row["monotone"] for row in rows),
            "all_profiles_discrete_concave": all(row["discrete_concave"] for row in rows),
            "all_profiles_have_finite_cut_bounds": all(row["cut_count_bound"] > 0 for row in rows),
            "all_support_bounds_valid": all(row["support_bound_valid"] for row in rows),
            "all_zero_slope_certificates_valid": all(
                row["zero_slope_certificates_valid"] for row in rows
            ),
        },
        "rows": rows,
        "solver": "HiGHS via scipy.optimize.linprog",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / label
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    stem.with_name(f"{stem.name}_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="service_envelope_2025")
    args = parser.parse_args()
    summary = run_audit(label=args.label)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
