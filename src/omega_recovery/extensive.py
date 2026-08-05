from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .recourse import build_recourse_rows
from .solver import SOLVER_NAME, SOLVER_VERSION
from .types import NetworkInstance, Scenario


class _Variables:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.integrality: list[int] = []
        self.objective: list[float] = []

    def add(
        self,
        name: str,
        *,
        lower: float = 0.0,
        upper: float = np.inf,
        integer: bool = False,
        objective: float = 0.0,
    ) -> int:
        index = len(self.names)
        self.names.append(name)
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.integrality.append(1 if integer else 0)
        self.objective.append(float(objective))
        return index


class _Constraints:
    def __init__(self) -> None:
        self.rows: list[int] = []
        self.columns: list[int] = []
        self.values: list[float] = []
        self.lower: list[float] = []
        self.upper: list[float] = []

    def add(self, entries: Iterable[tuple[int, float]], lower: float, upper: float) -> None:
        row = len(self.lower)
        for column, value in entries:
            if abs(value) > 1e-14:
                self.rows.append(row)
                self.columns.append(int(column))
                self.values.append(float(value))
        self.lower.append(float(lower))
        self.upper.append(float(upper))

    def build(self, variable_count: int) -> LinearConstraint:
        matrix = coo_matrix(
            (self.values, (self.rows, self.columns)),
            shape=(len(self.lower), variable_count),
        ).tocsr()
        return LinearConstraint(
            matrix,
            np.asarray(self.lower, dtype=float),
            np.asarray(self.upper, dtype=float),
        )


@dataclass(frozen=True)
class ExtensiveFormSolution:
    success: bool
    status: int
    message: str
    objective: float
    first_stage_cost: float
    worst_recourse_cost: float
    units: dict[str, float]
    reservations: dict[str, float]
    scenario_costs: dict[str, float]
    scenario_recovery_rates: dict[str, float]
    scenario_flows: dict[str, dict[str, float]]
    variable_count: int
    constraint_count: int
    mip_gap: float
    solve_seconds: float
    solver: str
    solver_version: str


def _stage_cost(instance: NetworkInstance, units: dict[str, float], reservations: dict[str, float]) -> float:
    resources = instance.resource_by_id
    return float(
        sum(
            resources[key].fixed_cost_per_unit * value
            + resources[key].reservation_cost_per_unit * reservations.get(key, 0.0)
            for key, value in units.items()
        )
    )


def solve_extensive_form(
    instance: NetworkInstance,
    scenarios: tuple[Scenario, ...] | list[Scenario],
    *,
    service_target: float,
    time_limit_seconds: float = 300.0,
    mip_rel_gap: float = 0.0,
) -> ExtensiveFormSolution:
    """Solve the finite-scenario robust two-stage model as one MILP."""

    scenario_items = tuple(scenarios)
    if not scenario_items:
        raise ValueError("At least one scenario is required")
    variables = _Variables()
    constraints = _Constraints()
    resource_by_id = instance.resource_by_id
    unit_variables: dict[str, int] = {}
    reservation_variables: dict[str, int] = {}

    for resource in instance.resources:
        if resource.protectable:
            lower, upper = 0.0, float(resource.max_units)
        else:
            lower = upper = float(resource.max_units)
        unit_variables[resource.resource_id] = variables.add(
            f"units[{resource.resource_id}]",
            lower=lower,
            upper=upper,
            integer=True,
            objective=resource.fixed_cost_per_unit,
        )
        if resource.protectable:
            reservation_variables[resource.resource_id] = variables.add(
                f"reservation[{resource.resource_id}]",
                upper=resource.nominal_capacity * resource.max_units,
                objective=resource.reservation_cost_per_unit,
            )
        else:
            reservation_variables[resource.resource_id] = variables.add(
                f"reservation[{resource.resource_id}]",
                lower=resource.nominal_capacity * resource.max_units,
                upper=resource.nominal_capacity * resource.max_units,
                objective=resource.reservation_cost_per_unit,
            )
        constraints.add(
            [
                (reservation_variables[resource.resource_id], 1.0),
                (unit_variables[resource.resource_id], -resource.nominal_capacity),
            ],
            -np.inf,
            0.0,
        )

    theta_variables: dict[str, int] = {}
    for scenario in scenario_items:
        theta_variables[scenario.scenario_id] = variables.add(
            f"theta[{scenario.scenario_id}]", lower=0.0, objective=0.0
        )
    theta = variables.add("theta", lower=0.0, objective=1.0)
    for scenario in scenario_items:
        constraints.add(
            [(theta_variables[scenario.scenario_id], 1.0), (theta, -1.0)],
            -np.inf,
            0.0,
        )

    flow_variables: dict[tuple[str, str], int] = {}
    rows_by_scenario = {}
    for scenario in scenario_items:
        rows = build_recourse_rows(instance, scenario, service_target, include_service=True)
        rows_by_scenario[scenario.scenario_id] = rows
        for path in rows.paths:
            flow_variables[(scenario.scenario_id, path.path_id)] = variables.add(
                f"flow[{scenario.scenario_id},{path.path_id}]", lower=0.0
            )
        for row_index, right_hand_side in enumerate(rows.right_hand_sides):
            entries: list[tuple[int, float]] = []
            for column, coefficient in zip(
                rows.matrix.getrow(row_index).indices,
                rows.matrix.getrow(row_index).data,
            ):
                path = rows.paths[int(column)]
                entries.append((flow_variables[(scenario.scenario_id, path.path_id)], float(coefficient)))
            for resource_id, coefficient in right_hand_side.unit_coefficients.items():
                entries.append((unit_variables[resource_id], -float(coefficient)))
            for resource_id, coefficient in right_hand_side.reservation_coefficients.items():
                entries.append((reservation_variables[resource_id], -float(coefficient)))
            constraints.add(entries, -np.inf, right_hand_side.constant)
        recourse_entries = [
            (
                flow_variables[(scenario.scenario_id, path.path_id)],
                float(path.transport_cost),
            )
            for path in rows.paths
        ]
        recourse_entries.append((theta_variables[scenario.scenario_id], -1.0))
        constraints.add(recourse_entries, -np.inf, 0.0)

    result = milp(
        c=np.asarray(variables.objective, dtype=float),
        integrality=np.asarray(variables.integrality, dtype=int),
        bounds=Bounds(
            np.asarray(variables.lower, dtype=float),
            np.asarray(variables.upper, dtype=float),
        ),
        constraints=constraints.build(len(variables.names)),
        options={"time_limit": float(time_limit_seconds), "mip_rel_gap": float(mip_rel_gap)},
    )
    vector = None if result.x is None else np.asarray(result.x, dtype=float)
    units = {
        resource_id: 0.0 if vector is None else float(vector[index])
        for resource_id, index in unit_variables.items()
    }
    reservations = {
        resource_id: 0.0 if vector is None else float(vector[index])
        for resource_id, index in reservation_variables.items()
    }
    scenario_costs: dict[str, float] = {}
    scenario_recovery_rates: dict[str, float] = {}
    scenario_flows: dict[str, dict[str, float]] = {}
    if vector is not None:
        for scenario in scenario_items:
            flow_values = {
                path.path_id: float(vector[flow_variables[(scenario.scenario_id, path.path_id)]])
                for path in rows_by_scenario[scenario.scenario_id].paths
            }
            scenario_flows[scenario.scenario_id] = flow_values
            scenario_costs[scenario.scenario_id] = float(
                sum(
                    path.transport_cost * flow_values[path.path_id]
                    for path in rows_by_scenario[scenario.scenario_id].paths
                )
            )
            total_demand = sum(scenario.demand_values.values())
            recovered = sum(flow_values.values())
            scenario_recovery_rates[scenario.scenario_id] = (
                recovered / total_demand if total_demand > 0 else 1.0
            )
    first_stage_cost = _stage_cost(instance, units, reservations)
    worst_recourse_cost = max(scenario_costs.values(), default=float("inf"))
    objective = first_stage_cost + worst_recourse_cost
    mip_gap = float(result.mip_gap) if result.mip_gap is not None else float("nan")
    return ExtensiveFormSolution(
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        objective=float(objective),
        first_stage_cost=first_stage_cost,
        worst_recourse_cost=worst_recourse_cost,
        units=units,
        reservations=reservations,
        scenario_costs=scenario_costs,
        scenario_recovery_rates=scenario_recovery_rates,
        scenario_flows=scenario_flows,
        variable_count=len(variables.names),
        constraint_count=len(constraints.lower),
        mip_gap=mip_gap,
        solve_seconds=float(getattr(result, "execution_time", float("nan"))),
        solver=SOLVER_NAME,
        solver_version=SOLVER_VERSION,
    )
