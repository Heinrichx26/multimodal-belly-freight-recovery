from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, order=True)
class TimeNode:
    """A location-time state in a time-expanded network."""

    location: str
    time: int


@dataclass(frozen=True)
class TimeArc:
    """A directed movement or waiting arc.

    ``resource_usage`` contains the amount of each shared resource consumed
    by one unit of flow on the arc.  The model only admits arcs with
    nondecreasing time.
    """

    arc_id: str
    from_node: TimeNode
    to_node: TimeNode
    mode: str
    cost_per_unit: float
    resource_usage: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.to_node.time < self.from_node.time:
            raise ValueError(f"Arc {self.arc_id} moves backward in time")
        if self.cost_per_unit < 0:
            raise ValueError(f"Arc {self.arc_id} has a negative cost")
        if any(value < 0 for value in self.resource_usage.values()):
            raise ValueError(f"Arc {self.arc_id} has negative resource use")


@dataclass(frozen=True)
class Demand:
    """A time-sensitive commodity that must be recovered by a deadline."""

    demand_id: str
    origin: str
    destination: str
    release_time: int
    deadline: int
    nominal_quantity: float
    demand_deviation: float = 0.0
    priority: float = 1.0

    def __post_init__(self) -> None:
        if self.deadline < self.release_time:
            raise ValueError(f"Demand {self.demand_id} has an invalid time window")
        if self.nominal_quantity < 0 or self.demand_deviation < 0:
            raise ValueError(f"Demand {self.demand_id} has a negative quantity")


@dataclass(frozen=True)
class Resource:
    """A shared capacity or access resource controlled before uncertainty.

    ``nominal_capacity`` is the capacity provided by one activated unit.
    ``max_units`` is an integer first-stage decision.  A protectable resource
    can be left inactive; an always-available resource is fixed at its maximum
    number of units.  The continuous reservation variable in the optimization
    model is capped by ``nominal_capacity * units`` and can carry a marginal
    protection cost.
    """

    resource_id: str
    nominal_capacity: float
    max_units: int = 1
    fixed_cost_per_unit: float = 0.0
    reservation_cost_per_unit: float = 0.0
    protectable: bool = True
    capacity_deviation: float = 0.0
    resource_type: str = "shared_capacity"

    def __post_init__(self) -> None:
        if self.nominal_capacity <= 0:
            raise ValueError(f"Resource {self.resource_id} needs positive capacity")
        if self.max_units < 1:
            raise ValueError(f"Resource {self.resource_id} needs at least one unit")
        if self.fixed_cost_per_unit < 0 or self.reservation_cost_per_unit < 0:
            raise ValueError(f"Resource {self.resource_id} has a negative cost")
        if self.capacity_deviation < 0 or self.capacity_deviation > self.nominal_capacity:
            raise ValueError(f"Resource {self.resource_id} has an invalid capacity deviation")


@dataclass(frozen=True)
class Path:
    """A time-feasible path for one demand."""

    path_id: str
    demand_id: str
    arc_ids: tuple[str, ...]
    departure_time: int
    arrival_time: int
    transport_cost: float
    resource_usage: Mapping[str, float] = field(default_factory=dict)
    modes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.arrival_time < self.departure_time:
            raise ValueError(f"Path {self.path_id} moves backward in time")
        if self.transport_cost < 0:
            raise ValueError(f"Path {self.path_id} has a negative cost")
        if any(value < 0 for value in self.resource_usage.values()):
            raise ValueError(f"Path {self.path_id} has negative resource use")


@dataclass(frozen=True)
class Scenario:
    """One joint demand-capacity state used by the finite robust model."""

    scenario_id: str
    demand_values: Mapping[str, float]
    resource_capacities: Mapping[str, float]
    probability: float = 1.0
    source: str = "finite_budget"
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.probability < 0:
            raise ValueError(f"Scenario {self.scenario_id} has a negative probability")
        if any(value < 0 for value in self.demand_values.values()):
            raise ValueError(f"Scenario {self.scenario_id} has negative demand")
        if any(value < 0 for value in self.resource_capacities.values()):
            raise ValueError(f"Scenario {self.scenario_id} has negative capacity")


@dataclass(frozen=True)
class NetworkInstance:
    """A complete generic recovery instance."""

    nodes: tuple[TimeNode, ...]
    arcs: tuple[TimeArc, ...]
    demands: tuple[Demand, ...]
    resources: tuple[Resource, ...]
    paths: tuple[Path, ...]
    name: str = "instance"

    def __post_init__(self) -> None:
        demand_ids = {item.demand_id for item in self.demands}
        resource_ids = {item.resource_id for item in self.resources}
        arc_ids = {item.arc_id for item in self.arcs}
        if len(demand_ids) != len(self.demands):
            raise ValueError("Demand identifiers must be unique")
        if len(resource_ids) != len(self.resources):
            raise ValueError("Resource identifiers must be unique")
        if len(arc_ids) != len(self.arcs):
            raise ValueError("Arc identifiers must be unique")
        for path in self.paths:
            if path.demand_id not in demand_ids:
                raise ValueError(f"Path {path.path_id} references an unknown demand")
            if any(resource not in resource_ids for resource in path.resource_usage):
                raise ValueError(f"Path {path.path_id} references an unknown resource")
            if any(arc not in arc_ids for arc in path.arc_ids):
                raise ValueError(f"Path {path.path_id} references an unknown arc")

    @property
    def demand_by_id(self) -> dict[str, Demand]:
        return {item.demand_id: item for item in self.demands}

    @property
    def resource_by_id(self) -> dict[str, Resource]:
        return {item.resource_id: item for item in self.resources}

    @property
    def paths_by_demand(self) -> dict[str, tuple[Path, ...]]:
        grouped: dict[str, list[Path]] = {item.demand_id: [] for item in self.demands}
        for path in self.paths:
            grouped[path.demand_id].append(path)
        return {key: tuple(value) for key, value in grouped.items()}


@dataclass(frozen=True)
class FirstStageDecision:
    """Values of the activation and capacity-protection decisions."""

    units: Mapping[str, float]
    reservations: Mapping[str, float]

