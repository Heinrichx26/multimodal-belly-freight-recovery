from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable

import numpy as np

from .types import NetworkInstance, Scenario


@dataclass(frozen=True)
class BudgetUncertainty:
    """Finite scenario approximation of separate demand and capacity budgets."""

    demand_budget: float = 0.0
    capacity_budget: float = 0.0
    max_scenarios: int = 256
    seed: int = 20260803

    def __post_init__(self) -> None:
        if self.demand_budget < 0 or self.capacity_budget < 0:
            raise ValueError("Uncertainty budgets must be nonnegative")
        if self.max_scenarios < 1:
            raise ValueError("max_scenarios must be positive")


def _budget_vectors(size: int, budget: float) -> list[tuple[float, ...]]:
    """Enumerate binary and one fractional budget vertices.

    The resulting finite set contains the nominal point, all deviations up to
    the integer part of the budget, and fractional vertices when the budget
    has a fractional part.  For the small exactness instances this is the
    complete vertex set of the cardinality-budget polytope.
    """

    if size == 0:
        return [()]
    integer_part = int(np.floor(budget + 1e-12))
    fractional = float(budget - integer_part)
    vectors: set[tuple[float, ...]] = {tuple(0.0 for _ in range(size))}
    for count in range(1, min(integer_part, size) + 1):
        for selected in combinations(range(size), count):
            vector = [0.0] * size
            for position in selected:
                vector[position] = 1.0
            vectors.add(tuple(vector))
    if fractional > 1e-10 and integer_part < size:
        for full_count in range(0, min(integer_part, size - 1) + 1):
            for full_selected in combinations(range(size), full_count):
                remaining = [index for index in range(size) if index not in full_selected]
                for fractional_position in remaining:
                    vector = [0.0] * size
                    for position in full_selected:
                        vector[position] = 1.0
                    vector[fractional_position] = fractional
                    vectors.add(tuple(vector))
    return sorted(vectors)


def _select_joint_vectors(
    demand_vectors: list[tuple[float, ...]],
    capacity_vectors: list[tuple[float, ...]],
    limit: int,
    seed: int,
) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    candidates = list(product(demand_vectors, capacity_vectors))
    if len(candidates) <= limit:
        return candidates
    rng = np.random.default_rng(seed)
    selected: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    nominal = (demand_vectors[0], capacity_vectors[0])
    if nominal in candidates:
        selected.append(nominal)
    demand_only = [(demand, capacity_vectors[0]) for demand in demand_vectors[1:]]
    capacity_only = [(demand_vectors[0], capacity) for capacity in capacity_vectors[1:]]
    selected.extend(demand_only[: max(0, limit - len(selected))])
    selected.extend(capacity_only[: max(0, limit - len(selected))])
    selected = selected[:limit]
    remaining = [item for item in candidates if item not in selected]
    if remaining and len(selected) < limit:
        order = rng.permutation(len(remaining))
        selected.extend(remaining[index] for index in order[: limit - len(selected)])
    return selected


def generate_budget_scenarios(
    instance: NetworkInstance,
    uncertainty: BudgetUncertainty,
) -> tuple[Scenario, ...]:
    """Generate joint high-demand/low-capacity states for an instance."""

    demands = instance.demands
    resources = instance.resources
    demand_vectors = _budget_vectors(len(demands), uncertainty.demand_budget)
    capacity_vectors = _budget_vectors(len(resources), uncertainty.capacity_budget)
    selected = _select_joint_vectors(
        demand_vectors,
        capacity_vectors,
        uncertainty.max_scenarios,
        uncertainty.seed,
    )
    if not selected:
        raise ValueError("No scenarios were generated")

    probability = 1.0 / len(selected)
    scenarios: list[Scenario] = []
    for position, (d_vector, c_vector) in enumerate(selected):
        demand_values = {
            demand.demand_id: float(
                demand.nominal_quantity + demand.demand_deviation * d_vector[index]
            )
            for index, demand in enumerate(demands)
        }
        resource_capacities = {
            resource.resource_id: float(
                max(0.0, resource.nominal_capacity - resource.capacity_deviation * c_vector[index])
            )
            for index, resource in enumerate(resources)
        }
        source = "nominal" if not any(d_vector) and not any(c_vector) else "finite_budget"
        scenarios.append(
            Scenario(
                scenario_id=f"s{position:04d}",
                demand_values=demand_values,
                resource_capacities=resource_capacities,
                probability=probability,
                source=source,
                metadata={
                    "demand_budget": str(uncertainty.demand_budget),
                    "capacity_budget": str(uncertainty.capacity_budget),
                    "demand_deviation_count": str(sum(value > 0 for value in d_vector)),
                    "capacity_deviation_count": str(sum(value > 0 for value in c_vector)),
                },
            )
        )
    return tuple(scenarios)


def normalize_probabilities(scenarios: Iterable[Scenario]) -> tuple[Scenario, ...]:
    """Return scenarios with probabilities normalized without changing states."""

    items = tuple(scenarios)
    total = sum(item.probability for item in items)
    if total <= 0:
        raise ValueError("Scenario probabilities must have positive total mass")
    return tuple(
        Scenario(
            scenario_id=item.scenario_id,
            demand_values=item.demand_values,
            resource_capacities=item.resource_capacities,
            probability=item.probability / total,
            source=item.source,
            metadata=item.metadata,
        )
        for item in items
    )
