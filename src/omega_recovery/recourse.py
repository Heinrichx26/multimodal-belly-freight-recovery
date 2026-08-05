from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from .types import NetworkInstance, Path, Scenario


@dataclass(frozen=True)
class AffineRHS:
    """Right-hand side that is affine in first-stage units and reservations."""

    constant: float = 0.0
    unit_coefficients: Mapping[str, float] = None  # type: ignore[assignment]
    reservation_coefficients: Mapping[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.unit_coefficients is None:
            object.__setattr__(self, "unit_coefficients", {})
        if self.reservation_coefficients is None:
            object.__setattr__(self, "reservation_coefficients", {})

    def evaluate(self, units: Mapping[str, float], reservations: Mapping[str, float]) -> float:
        return float(
            self.constant
            + sum(self.unit_coefficients.get(key, 0.0) * units.get(key, 0.0) for key in self.unit_coefficients)
            + sum(
                self.reservation_coefficients.get(key, 0.0) * reservations.get(key, 0.0)
                for key in self.reservation_coefficients
            )
        )


@dataclass(frozen=True)
class RecourseRows:
    paths: tuple[Path, ...]
    row_labels: tuple[str, ...]
    matrix: csr_matrix
    right_hand_sides: tuple[AffineRHS, ...]
    objective: np.ndarray
    service_target: float

    def rhs(self, units: Mapping[str, float], reservations: Mapping[str, float]) -> np.ndarray:
        return np.asarray(
            [item.evaluate(units, reservations) for item in self.right_hand_sides],
            dtype=float,
        )


@dataclass(frozen=True)
class RecourseSolution:
    success: bool
    feasible: bool
    status: int
    message: str
    objective: float
    flow: np.ndarray | None
    dual_marginals: np.ndarray | None
    recovered_quantity: float
    maximum_recovery: float | None = None
    maximum_recovery_dual: np.ndarray | None = None


def _path_index(instance: NetworkInstance) -> tuple[Path, ...]:
    return tuple(instance.paths)


def build_recourse_rows(
    instance: NetworkInstance,
    scenario: Scenario,
    service_target: float,
    *,
    include_service: bool = True,
) -> RecourseRows:
    """Build the common path-flow LP rows for one uncertainty state."""

    paths = _path_index(instance)
    path_position = {path.path_id: position for position, path in enumerate(paths)}
    rows: list[dict[int, float]] = []
    labels: list[str] = []
    right_hand_sides: list[AffineRHS] = []

    for demand in instance.demands:
        row = {
            path_position[path.path_id]: 1.0
            for path in paths
            if path.demand_id == demand.demand_id
        }
        rows.append(row)
        labels.append(f"demand[{demand.demand_id}]")
        right_hand_sides.append(
            AffineRHS(constant=float(scenario.demand_values[demand.demand_id]))
        )

    for resource in instance.resources:
        row = {
            path_position[path.path_id]: float(path.resource_usage.get(resource.resource_id, 0.0))
            for path in paths
            if path.resource_usage.get(resource.resource_id, 0.0) > 0.0
        }
        if not row:
            continue
        rows.append(row)
        labels.append(f"capacity[{resource.resource_id}]")
        rows.append(row.copy())
        labels.append(f"reservation[{resource.resource_id}]")
        right_hand_sides.extend(
            [
                AffineRHS(
                    unit_coefficients={
                        resource.resource_id: float(
                            scenario.resource_capacities[resource.resource_id]
                        )
                    }
                ),
                AffineRHS(
                    reservation_coefficients={resource.resource_id: 1.0}
                ),
            ]
        )

    if include_service:
        rows.append({position: -1.0 for position in range(len(paths))})
        labels.append("service_floor")
        total_demand = sum(float(value) for value in scenario.demand_values.values())
        right_hand_sides.append(AffineRHS(constant=-float(service_target * total_demand)))

    row_indices: list[int] = []
    column_indices: list[int] = []
    values: list[float] = []
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            row_indices.append(row_index)
            column_indices.append(column)
            values.append(value)
    matrix = csr_matrix(
        (values, (row_indices, column_indices)),
        shape=(len(rows), len(paths)),
        dtype=float,
    )
    objective = np.asarray([float(path.transport_cost) for path in paths], dtype=float)
    return RecourseRows(
        paths=paths,
        row_labels=tuple(labels),
        matrix=matrix,
        right_hand_sides=tuple(right_hand_sides),
        objective=objective,
        service_target=float(service_target),
    )


def solve_recourse(
    instance: NetworkInstance,
    scenario: Scenario,
    units: Mapping[str, float],
    reservations: Mapping[str, float],
    service_target: float,
) -> RecourseSolution:
    rows = build_recourse_rows(instance, scenario, service_target, include_service=True)
    right_hand_side = rows.rhs(units, reservations)
    result = linprog(
        rows.objective,
        A_ub=rows.matrix,
        b_ub=right_hand_side,
        bounds=(0.0, None),
        method="highs",
    )
    flow = None if result.x is None else np.asarray(result.x, dtype=float)
    recovered = 0.0 if flow is None else float(np.sum(flow))
    dual = None
    if result.ineqlin is not None and result.ineqlin.marginals is not None:
        dual = np.asarray(result.ineqlin.marginals, dtype=float)
    return RecourseSolution(
        success=bool(result.success),
        feasible=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        objective=float(result.fun) if result.fun is not None else float("inf"),
        flow=flow,
        dual_marginals=dual,
        recovered_quantity=recovered,
    )


def solve_max_recovery(
    instance: NetworkInstance,
    scenario: Scenario,
    units: Mapping[str, float],
    reservations: Mapping[str, float],
    service_target: float,
) -> RecourseSolution:
    """Solve the maximum-recovery LP used to generate feasibility cuts."""

    rows = build_recourse_rows(instance, scenario, service_target, include_service=False)
    right_hand_side = rows.rhs(units, reservations)
    result = linprog(
        -np.ones(len(rows.paths), dtype=float),
        A_ub=rows.matrix,
        b_ub=right_hand_side,
        bounds=(0.0, None),
        method="highs",
    )
    flow = None if result.x is None else np.asarray(result.x, dtype=float)
    maximum = 0.0 if flow is None else float(np.sum(flow))
    dual = None
    if result.ineqlin is not None and result.ineqlin.marginals is not None:
        # linprog solves min(-recovery).  Negating its nonpositive inequality
        # marginals gives a nonnegative dual certificate for max recovery.
        dual = -np.asarray(result.ineqlin.marginals, dtype=float)
    total_demand = sum(float(value) for value in scenario.demand_values.values())
    target = float(service_target * total_demand)
    feasible = bool(result.success and maximum + 1e-8 >= target)
    return RecourseSolution(
        success=bool(result.success),
        feasible=feasible,
        status=int(result.status),
        message=str(result.message),
        objective=-maximum if result.fun is not None else float("inf"),
        flow=flow,
        dual_marginals=None,
        recovered_quantity=maximum,
        maximum_recovery=maximum,
        maximum_recovery_dual=dual,
    )
