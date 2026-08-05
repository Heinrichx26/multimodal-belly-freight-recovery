"""Robust service-envelope audits and finite dual-cut bounds.

The service envelope is the minimum, over joint uncertainty states, of the
maximum recoverable share.  It is used here as an independent audit of the
concavity result that supports service-feasibility cuts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb
from typing import Iterable, Mapping

import numpy as np

from .recourse import RecourseSolution, build_recourse_rows, solve_max_recovery
from .types import NetworkInstance, Scenario


@dataclass(frozen=True)
class EnvelopeSupportCertificate:
    """A dual upper-support certificate for a robust service envelope."""

    scenario_id: str
    envelope_value: float
    scenario_recovery_share: float
    support_value: float
    directional_slope: float
    normalized_directional_slope: float
    dual_row_count: int


def robust_service_envelope(
    instance: NetworkInstance,
    scenarios: Iterable[Scenario],
    units: dict[str, float],
    reservations: dict[str, float],
) -> float:
    """Return the minimum scenario recovery rate for a fixed preparation."""

    rates: list[float] = []
    for scenario in scenarios:
        solution = solve_max_recovery(
            instance,
            scenario,
            units,
            reservations,
            service_target=0.0,
        )
        total_demand = float(sum(scenario.demand_values.values()))
        rates.append(solution.maximum_recovery / total_demand if total_demand > 0 else 1.0)
    if not rates:
        raise ValueError("At least one scenario is required")
    return float(min(rates))


def envelope_support_certificate(
    instance: NetworkInstance,
    scenarios: Iterable[Scenario],
    units: Mapping[str, float],
    reservations: Mapping[str, float],
    direction_units: Mapping[str, float],
    direction_reservations: Mapping[str, float],
    *,
    tolerance: float = 1e-8,
) -> EnvelopeSupportCertificate:
    """Return an active-state dual bound along a nonnegative ray.

    The returned slope bounds the increase of the robust guaranteed service
    share for every feasible point on the ray.  A zero slope is an exact
    saturation certificate up to the domain boundary.
    """

    if any(float(value) < -tolerance for value in direction_units.values()):
        raise ValueError("direction_units must be nonnegative")
    if any(float(value) < -tolerance for value in direction_reservations.values()):
        raise ValueError("direction_reservations must be nonnegative")

    scenario_items = tuple(scenarios)
    if not scenario_items:
        raise ValueError("At least one scenario is required")
    evaluations: list[tuple[float, Scenario, RecourseSolution]] = []
    for scenario in scenario_items:
        solution = solve_max_recovery(
            instance,
            scenario,
            units,
            reservations,
            service_target=0.0,
        )
        if (
            not solution.success
            or solution.maximum_recovery is None
            or solution.maximum_recovery_dual is None
        ):
            raise ValueError(
                f"Maximum-recovery dual unavailable for scenario {scenario.scenario_id}"
            )
        total_demand = float(sum(scenario.demand_values.values()))
        share = (
            solution.maximum_recovery / total_demand
            if total_demand > 0.0
            else 1.0
        )
        evaluations.append((float(share), scenario, solution))

    envelope_value, active_scenario, active_solution = min(
        evaluations,
        key=lambda item: (item[0], item[1].scenario_id),
    )
    total_demand = float(sum(active_scenario.demand_values.values()))
    rows = build_recourse_rows(
        instance,
        active_scenario,
        service_target=0.0,
        include_service=False,
    )
    dual = np.asarray(active_solution.maximum_recovery_dual, dtype=float)
    if len(dual) != len(rows.right_hand_sides):
        raise ValueError("Maximum-recovery dual dimension does not match recourse rows")
    support_value = float(
        sum(
            dual[index] * rhs.evaluate(units, reservations)
            for index, rhs in enumerate(rows.right_hand_sides)
        )
    )
    directional_slope = float(
        sum(
            dual[index]
            * (
                sum(
                    coefficient * float(direction_units.get(resource_id, 0.0))
                    for resource_id, coefficient in rhs.unit_coefficients.items()
                )
                + sum(
                    coefficient * float(direction_reservations.get(resource_id, 0.0))
                    for resource_id, coefficient in rhs.reservation_coefficients.items()
                )
            )
            for index, rhs in enumerate(rows.right_hand_sides)
        )
    )
    return EnvelopeSupportCertificate(
        scenario_id=active_scenario.scenario_id,
        envelope_value=float(envelope_value),
        scenario_recovery_share=float(envelope_value),
        support_value=support_value,
        directional_slope=directional_slope,
        normalized_directional_slope=(
            directional_slope / total_demand if total_demand > 0.0 else 0.0
        ),
        dual_row_count=len(dual),
    )


def support_upper_bound(
    certificate: EnvelopeSupportCertificate,
    steps: float,
) -> float:
    """Evaluate the certificate's affine upper bound after ``steps`` units."""

    if steps < 0.0:
        raise ValueError("steps must be nonnegative")
    return float(
        certificate.envelope_value
        + steps * certificate.normalized_directional_slope
    )


def activation_profile(
    instance: NetworkInstance,
    scenarios: Iterable[Scenario],
    resource_id: str,
    *,
    unit_count: int = 3,
    background_units: float | None = None,
    background_reservation_fraction: float | None = None,
) -> tuple[float, ...]:
    """Evaluate the robust service envelope along one integer resource ray.

    The selected resource is given ``unit_count`` possible units.  All other
    resources are held at their maximum units and full reservation when
    ``background_units`` is ``None``.  A numeric ``background_units`` fixes
    every other resource at that unit level.  The selected resource is
    assigned ``k`` units and a full reservation for those units at profile
    point ``k``.
    """

    if unit_count < 1:
        raise ValueError("unit_count must be positive")
    if (
        background_reservation_fraction is not None
        and not 0.0 <= background_reservation_fraction <= 1.0
    ):
        raise ValueError("background_reservation_fraction must lie in [0, 1]")
    resource_by_id = instance.resource_by_id
    if resource_id not in resource_by_id:
        raise KeyError(resource_id)
    selected = resource_by_id[resource_id]
    if selected.max_units != unit_count:
        selected = replace(selected, max_units=unit_count)
        resources = tuple(
            selected if resource.resource_id == resource_id else resource
            for resource in instance.resources
        )
        instance = NetworkInstance(
            nodes=instance.nodes,
            arcs=instance.arcs,
            demands=instance.demands,
            resources=resources,
            paths=instance.paths,
            name=f"{instance.name}_envelope_{resource_id}",
        )
    scenario_items = tuple(scenarios)
    profile: list[float] = []
    for k in range(unit_count + 1):
        units = {
            resource.resource_id: float(
                k
                if resource.resource_id == resource_id
                else (
                    resource.max_units
                    if background_units is None
                    else background_units
                )
            )
            for resource in instance.resources
        }
        reservations = {}
        for resource in instance.resources:
            if resource.resource_id == resource_id:
                reservations[resource.resource_id] = float(
                    resource.nominal_capacity * units[resource.resource_id]
                )
            elif background_reservation_fraction is None:
                reservations[resource.resource_id] = float(
                    resource.nominal_capacity * units[resource.resource_id]
                )
            else:
                reservations[resource.resource_id] = float(
                    resource.nominal_capacity * background_reservation_fraction
                )
        profile.append(robust_service_envelope(instance, scenario_items, units, reservations))
    return tuple(profile)


def first_differences(values: Iterable[float]) -> tuple[float, ...]:
    items = tuple(float(value) for value in values)
    return tuple(items[index + 1] - items[index] for index in range(len(items) - 1))


def is_discrete_concave(values: Iterable[float], tolerance: float = 1e-8) -> bool:
    differences = first_differences(values)
    return all(
        differences[index + 1] <= differences[index] + tolerance
        for index in range(len(differences) - 1)
    )


def dual_cut_count_bound(
    instance: NetworkInstance,
    scenarios: Iterable[Scenario],
) -> int:
    """Return a finite combinatorial bound on distinct dual cuts.

    For a scenario with ``n`` path variables and ``m`` upper-bound rows, each
    dual vertex is identified by at most ``m`` active inequalities among the
    ``n`` path inequalities and ``m`` sign inequalities.  The same argument
    applies to the maximum-recovery dual.  The resulting binomial count is a
    deliberately conservative correctness bound, not a runtime estimate.
    """

    scenario_items = tuple(scenarios)
    total = 0
    for scenario in scenario_items:
        cost_rows = build_recourse_rows(instance, scenario, 0.0, include_service=True)
        service_rows = build_recourse_rows(instance, scenario, 0.0, include_service=False)
        n = len(instance.paths)
        for rows in (cost_rows, service_rows):
            m = len(rows.right_hand_sides)
            total += comb(n + m, m)
    return int(total)


def profile_audit(values: Iterable[float], tolerance: float = 1e-8) -> dict[str, object]:
    """Summarize monotonicity and diminishing-return checks."""

    items = tuple(float(value) for value in values)
    differences = first_differences(items)
    return {
        "profile": items,
        "first_differences": differences,
        "monotone": all(
            items[index + 1] >= items[index] - tolerance
            for index in range(len(items) - 1)
        ),
        "discrete_concave": is_discrete_concave(items, tolerance=tolerance),
        "usable": bool(
            all(items[index + 1] >= items[index] - tolerance for index in range(len(items) - 1))
            and all(
                differences[index + 1] <= differences[index] + tolerance
                for index in range(len(differences) - 1)
            )
        ),
    }
