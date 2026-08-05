"""Small smoke test for the robust service-envelope theorem."""

from __future__ import annotations

import json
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


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "omega_synthetic" / "service_envelope_smoke.json"


def main() -> None:
    instance = generate_synthetic_instance(
        SyntheticDesign(family="hub-and-spoke", demand_count=4, horizon=8, seed=20260803)
    )
    scenarios = generate_budget_scenarios(
        instance,
        BudgetUncertainty(
            demand_budget=1.0,
            capacity_budget=1.0,
            max_scenarios=16,
            seed=20260803,
        ),
    )
    resource_id = instance.resources[0].resource_id
    profile = activation_profile(
        instance,
        scenarios,
        resource_id,
        unit_count=3,
        background_units=0.0,
    )
    audit = profile_audit(profile)
    selected = instance.resource_by_id[resource_id]
    zero_units = {resource.resource_id: 0.0 for resource in instance.resources}
    zero_reservations = {resource.resource_id: 0.0 for resource in instance.resources}
    certificate = envelope_support_certificate(
        instance,
        scenarios,
        zero_units,
        zero_reservations,
        {resource_id: 1.0},
        {resource_id: selected.nominal_capacity},
    )
    support_bound = support_upper_bound(certificate, 3.0)
    support_bound_holds = bool(profile[-1] <= support_bound + 1e-7)
    result = {
        "family": "hub-and-spoke",
        "demand_count": 4,
        "resource_id": resource_id,
        "scenario_count": len(scenarios),
        "profile_audit": audit,
        "dual_cut_count_bound": dual_cut_count_bound(instance, scenarios),
        "support_certificate": {
            "scenario_id": certificate.scenario_id,
            "envelope_value": certificate.envelope_value,
            "normalized_directional_slope": certificate.normalized_directional_slope,
            "three_unit_upper_bound": support_bound,
            "profile_endpoint_within_bound": support_bound_holds,
        },
        "support_bound_holds": support_bound_holds,
        "usable": bool(audit["usable"] and support_bound_holds),
        "solver": "HiGHS via scipy.optimize.linprog",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not result["usable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
