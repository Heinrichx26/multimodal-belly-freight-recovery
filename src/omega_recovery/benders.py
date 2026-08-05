from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .recourse import build_recourse_rows, solve_max_recovery, solve_recourse
from .solver import SOLVER_NAME, SOLVER_VERSION
from .types import NetworkInstance, Scenario


class _MasterVariables:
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


class _MasterConstraints:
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
class OptimalityCut:
    scenario_id: str
    constant: float
    coefficients: dict[tuple[str, str], float]


@dataclass(frozen=True)
class FeasibilityCut:
    scenario_id: str
    right_hand_side: float
    coefficients: dict[tuple[str, str], float]


@dataclass(frozen=True)
class BendersSolution:
    success: bool
    converged: bool
    status: int
    message: str
    objective: float
    lower_bound: float
    upper_bound: float
    first_stage_cost: float
    worst_recourse_cost: float
    units: dict[str, float]
    reservations: dict[str, float]
    scenario_costs: dict[str, float]
    scenario_recovery_rates: dict[str, float]
    scenario_flows: dict[str, dict[str, float]]
    iterations: int
    feasibility_cut_count: int
    optimality_cut_count: int
    log: tuple[dict[str, float | int | str], ...]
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


def _cut_signature(cut: OptimalityCut | FeasibilityCut) -> tuple:
    if isinstance(cut, OptimalityCut):
        return (
            "optimality",
            cut.scenario_id,
            round(cut.constant, 9),
            tuple(sorted((key, round(value, 9)) for key, value in cut.coefficients.items())),
        )
    return (
        "feasibility",
        cut.scenario_id,
        round(cut.right_hand_side, 9),
        tuple(sorted((key, round(value, 9)) for key, value in cut.coefficients.items())),
    )


def _make_optimality_cut(scenario_id: str, rows, dual: np.ndarray) -> OptimalityCut:
    constant = 0.0
    coefficients: dict[tuple[str, str], float] = {}
    for row_index, multiplier in enumerate(dual):
        rhs = rows.right_hand_sides[row_index]
        constant += float(multiplier) * rhs.constant
        for resource_id, coefficient in rhs.unit_coefficients.items():
            key = ("u", resource_id)
            coefficients[key] = coefficients.get(key, 0.0) + float(multiplier) * coefficient
        for resource_id, coefficient in rhs.reservation_coefficients.items():
            key = ("q", resource_id)
            coefficients[key] = coefficients.get(key, 0.0) + float(multiplier) * coefficient
    return OptimalityCut(scenario_id, float(constant), coefficients)


def _make_feasibility_cut(scenario_id: str, rows, dual: np.ndarray, target: float) -> FeasibilityCut:
    constant = 0.0
    coefficients: dict[tuple[str, str], float] = {}
    for row_index, multiplier in enumerate(dual):
        rhs = rows.right_hand_sides[row_index]
        constant += float(multiplier) * rhs.constant
        for resource_id, coefficient in rhs.unit_coefficients.items():
            key = ("u", resource_id)
            coefficients[key] = coefficients.get(key, 0.0) + float(multiplier) * coefficient
        for resource_id, coefficient in rhs.reservation_coefficients.items():
            key = ("q", resource_id)
            coefficients[key] = coefficients.get(key, 0.0) + float(multiplier) * coefficient
    return FeasibilityCut(
        scenario_id=scenario_id,
        right_hand_side=float(target - constant),
        coefficients=coefficients,
    )


def solve_branch_and_benders_cut(
    instance: NetworkInstance,
    scenarios: tuple[Scenario, ...] | list[Scenario],
    *,
    service_target: float,
    time_limit_seconds: float = 300.0,
    max_iterations: int = 200,
    tolerance: float = 1e-7,
) -> BendersSolution:
    """Solve the robust model with multi-cut incumbent-separation Benders.

    Each master solve branches on the bounded integer resource decisions.  At
    the incumbent, all scenario recourse LPs are separated simultaneously.
    Feasibility cuts use a maximum-recovery dual certificate; feasible
    recourse states produce optimality cuts.  With exact LP solves and a
    bounded integer master, the resulting branch-and-Benders-cut procedure is
    finite.
    """

    scenario_items = tuple(scenarios)
    if not scenario_items:
        raise ValueError("At least one scenario is required")
    variables = _MasterVariables()
    unit_variables: dict[str, int] = {}
    reservation_variables: dict[str, int] = {}
    for resource in instance.resources:
        if resource.protectable:
            unit_lower, unit_upper = 0.0, float(resource.max_units)
        else:
            unit_lower = unit_upper = float(resource.max_units)
        unit_variables[resource.resource_id] = variables.add(
            f"units[{resource.resource_id}]",
            lower=unit_lower,
            upper=unit_upper,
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
            fixed = resource.nominal_capacity * resource.max_units
            reservation_variables[resource.resource_id] = variables.add(
                f"reservation[{resource.resource_id}]",
                lower=fixed,
                upper=fixed,
                objective=resource.reservation_cost_per_unit,
            )
    theta_s = {
        scenario.scenario_id: variables.add(f"theta[{scenario.scenario_id}]")
        for scenario in scenario_items
    }
    theta = variables.add("theta", objective=1.0)

    cuts: list[OptimalityCut | FeasibilityCut] = []
    signatures: set[tuple] = set()
    log: list[dict[str, float | int | str]] = []
    converged = False
    last_master_vector: np.ndarray | None = None
    last_master_bound = float("-inf")
    start_time = __import__("time").perf_counter()
    status = 1
    message = "Iteration limit reached"

    for iteration in range(1, max_iterations + 1):
        constraints = _MasterConstraints()
        for resource in instance.resources:
            constraints.add(
                [
                    (reservation_variables[resource.resource_id], 1.0),
                    (unit_variables[resource.resource_id], -resource.nominal_capacity),
                ],
                -np.inf,
                0.0,
            )
        for scenario in scenario_items:
            constraints.add(
                [(theta_s[scenario.scenario_id], 1.0), (theta, -1.0)],
                -np.inf,
                0.0,
            )
        for cut in cuts:
            if isinstance(cut, OptimalityCut):
                entries = [(theta_s[cut.scenario_id], 1.0)]
                for key, coefficient in cut.coefficients.items():
                    entries.append(
                        (
                            unit_variables[key[1]] if key[0] == "u" else reservation_variables[key[1]],
                            -coefficient,
                        )
                    )
                constraints.add(entries, cut.constant, np.inf)
            else:
                entries = []
                for key, coefficient in cut.coefficients.items():
                    entries.append(
                        (
                            unit_variables[key[1]] if key[0] == "u" else reservation_variables[key[1]],
                            coefficient,
                        )
                    )
                constraints.add(entries, cut.right_hand_side, np.inf)

        master = milp(
            c=np.asarray(variables.objective, dtype=float),
            integrality=np.asarray(variables.integrality, dtype=int),
            bounds=Bounds(
                np.asarray(variables.lower, dtype=float),
                np.asarray(variables.upper, dtype=float),
            ),
            constraints=constraints.build(len(variables.names)),
            options={"time_limit": float(time_limit_seconds), "mip_rel_gap": 0.0},
        )
        if master.x is None or not master.success:
            status = int(master.status)
            message = str(master.message)
            break
        vector = np.asarray(master.x, dtype=float)
        last_master_vector = vector
        last_master_bound = float(master.fun)
        units = {key: float(vector[index]) for key, index in unit_variables.items()}
        reservations = {key: float(vector[index]) for key, index in reservation_variables.items()}
        stage_cost = _stage_cost(instance, units, reservations)
        added = 0
        feasible_all = True
        recourse_costs: dict[str, float] = {}
        recourse_rates: dict[str, float] = {}
        recourse_flows: dict[str, dict[str, float]] = {}

        for scenario in scenario_items:
            recourse = solve_recourse(instance, scenario, units, reservations, service_target)
            if not recourse.feasible:
                feasible_all = False
                rows = build_recourse_rows(instance, scenario, service_target, include_service=False)
                certificate = solve_max_recovery(instance, scenario, units, reservations, service_target)
                target = service_target * sum(scenario.demand_values.values())
                if (
                    certificate.maximum_recovery is None
                    or certificate.maximum_recovery + tolerance >= target
                ):
                    # Numerical LP statuses can transiently report infeasibility
                    # near a tight target.  Treat a recovered target as feasible.
                    recourse = solve_recourse(instance, scenario, units, reservations, service_target)
                    if recourse.feasible:
                        feasible_all = True
                    else:
                        message = "Recourse LP reported an inconsistent feasibility status"
                        break
                else:
                    if certificate.maximum_recovery_dual is None:
                        message = "No maximum-recovery dual certificate was returned"
                        break
                    cut = _make_feasibility_cut(
                        scenario.scenario_id,
                        rows,
                        certificate.maximum_recovery_dual,
                        target,
                    )
                    signature = _cut_signature(cut)
                    if signature not in signatures:
                        cuts.append(cut)
                        signatures.add(signature)
                        added += 1
                    continue

            if recourse.feasible:
                recourse_costs[scenario.scenario_id] = recourse.objective
                total_demand = sum(scenario.demand_values.values())
                recourse_rates[scenario.scenario_id] = (
                    recourse.recovered_quantity / total_demand if total_demand > 0 else 1.0
                )
                if recourse.flow is not None:
                    recourse_flows[scenario.scenario_id] = {
                        path.path_id: float(recourse.flow[position])
                        for position, path in enumerate(instance.paths)
                    }
                if recourse.dual_marginals is None:
                    message = "No recourse dual vector was returned"
                    break
                rows = build_recourse_rows(instance, scenario, service_target, include_service=True)
                cut = _make_optimality_cut(
                    scenario.scenario_id,
                    rows,
                    recourse.dual_marginals,
                )
                theta_value = float(vector[theta_s[scenario.scenario_id]])
                cut_value = cut.constant + sum(
                    coefficient
                    * (units[key[1]] if key[0] == "u" else reservations[key[1]])
                    for key, coefficient in cut.coefficients.items()
                )
                if theta_value + tolerance < recourse.objective or abs(cut_value - recourse.objective) > 1e-5:
                    signature = _cut_signature(cut)
                    if signature not in signatures:
                        cuts.append(cut)
                        signatures.add(signature)
                        added += 1

        if message == "Recourse LP reported an inconsistent feasibility status" or message == "No maximum-recovery dual certificate was returned" or message == "No recourse dual vector was returned":
            break
        upper_bound = (
            stage_cost + max(recourse_costs.values(), default=float("inf"))
            if feasible_all and len(recourse_costs) == len(scenario_items)
            else float("inf")
        )
        gap = upper_bound - last_master_bound if np.isfinite(upper_bound) else float("inf")
        log.append(
            {
                "iteration": iteration,
                "master_lower_bound": last_master_bound,
                "incumbent_upper_bound": upper_bound,
                "absolute_gap": gap,
                "added_cuts": added,
                "feasible_all_scenarios": int(feasible_all and len(recourse_costs) == len(scenario_items)),
            }
        )
        if added == 0 and feasible_all and len(recourse_costs) == len(scenario_items):
            converged = True
            status = 0
            message = "Optimal solution found by multi-cut Benders separation"
            break

    elapsed = __import__("time").perf_counter() - start_time
    if last_master_vector is None:
        empty_units = {key: 0.0 for key in unit_variables}
        empty_reservations = {key: 0.0 for key in reservation_variables}
        return BendersSolution(
            success=False,
            converged=False,
            status=status,
            message=message,
            objective=float("inf"),
            lower_bound=float("inf"),
            upper_bound=float("inf"),
            first_stage_cost=float("inf"),
            worst_recourse_cost=float("inf"),
            units=empty_units,
            reservations=empty_reservations,
            scenario_costs={},
            scenario_recovery_rates={},
            scenario_flows={},
            iterations=len(log),
            feasibility_cut_count=sum(isinstance(item, FeasibilityCut) for item in cuts),
            optimality_cut_count=sum(isinstance(item, OptimalityCut) for item in cuts),
            log=tuple(log),
            solve_seconds=elapsed,
            solver=SOLVER_NAME,
            solver_version=SOLVER_VERSION,
        )

    units = {key: float(last_master_vector[index]) for key, index in unit_variables.items()}
    reservations = {key: float(last_master_vector[index]) for key, index in reservation_variables.items()}
    scenario_costs: dict[str, float] = {}
    scenario_rates: dict[str, float] = {}
    scenario_flows: dict[str, dict[str, float]] = {}
    for scenario in scenario_items:
        recourse = solve_recourse(instance, scenario, units, reservations, service_target)
        if recourse.feasible:
            scenario_costs[scenario.scenario_id] = recourse.objective
            total_demand = sum(scenario.demand_values.values())
            scenario_rates[scenario.scenario_id] = (
                recourse.recovered_quantity / total_demand if total_demand > 0 else 1.0
            )
            if recourse.flow is not None:
                scenario_flows[scenario.scenario_id] = {
                    path.path_id: float(recourse.flow[position])
                    for position, path in enumerate(instance.paths)
                }
    stage_cost = _stage_cost(instance, units, reservations)
    worst_recourse = max(scenario_costs.values(), default=float("inf"))
    upper_bound = stage_cost + worst_recourse
    objective = upper_bound if converged else float("inf")
    return BendersSolution(
        success=bool(converged),
        converged=bool(converged),
        status=status,
        message=message,
        objective=float(objective),
        lower_bound=float(last_master_bound),
        upper_bound=float(upper_bound),
        first_stage_cost=float(stage_cost),
        worst_recourse_cost=float(worst_recourse),
        units=units,
        reservations=reservations,
        scenario_costs=scenario_costs,
        scenario_recovery_rates=scenario_rates,
        scenario_flows=scenario_flows,
        iterations=len(log),
        feasibility_cut_count=sum(isinstance(item, FeasibilityCut) for item in cuts),
        optimality_cut_count=sum(isinstance(item, OptimalityCut) for item in cuts),
        log=tuple(log),
        solve_seconds=elapsed,
        solver=SOLVER_NAME,
        solver_version=SOLVER_VERSION,
    )
