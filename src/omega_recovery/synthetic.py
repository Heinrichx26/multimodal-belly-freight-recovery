from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .paths import enumerate_time_feasible_paths
from .types import Demand, NetworkInstance, Resource, TimeArc, TimeNode


@dataclass(frozen=True)
class SyntheticDesign:
    family: str
    demand_count: int = 8
    horizon: int = 8
    seed: int = 20260803


def _travel_arc(
    arc_id: str,
    origin: str,
    destination: str,
    departure: int,
    duration: int,
    mode: str,
    cost: float,
    resource_id: str,
    resource_capacity: float,
    resource_deviation: float,
    resources: dict[str, Resource],
) -> TimeArc:
    if resource_id not in resources:
        resources[resource_id] = Resource(
            resource_id=resource_id,
            nominal_capacity=resource_capacity,
            max_units=1,
            fixed_cost_per_unit=0.25 + 0.02 * (len(resources) % 5),
            reservation_cost_per_unit=0.015,
            protectable=True,
            capacity_deviation=resource_deviation,
            resource_type=mode,
        )
    return TimeArc(
        arc_id=arc_id,
        from_node=TimeNode(origin, departure),
        to_node=TimeNode(destination, departure + duration),
        mode=mode,
        cost_per_unit=cost,
        resource_usage={resource_id: 1.0},
    )


def _topology(family: str, horizon: int, resources: dict[str, Resource]) -> tuple[str, ...] | tuple[TimeArc, ...]:
    if family == "hub-and-spoke":
        locations = ("A", "B", "H")
        links = [
            ("A", "B", 2, "air", 0.95),
            ("B", "A", 2, "air", 0.95),
            ("A", "H", 2, "air", 0.70),
            ("H", "A", 2, "air", 0.70),
            ("H", "B", 2, "air", 0.70),
            ("B", "H", 2, "air", 0.70),
            ("A", "B", 3, "road", 1.35),
            ("B", "A", 3, "road", 1.35),
            ("A", "H", 3, "road", 1.05),
            ("H", "A", 3, "road", 1.05),
            ("H", "B", 3, "road", 1.05),
            ("B", "H", 3, "road", 1.05),
        ]
    elif family == "grid":
        locations = tuple(f"N{row}{column}" for row in range(2) for column in range(3))
        links = []
        for row in range(2):
            for column in range(3):
                here = f"N{row}{column}"
                if column < 2:
                    links.extend([(here, f"N{row}{column + 1}", 2, "road", 1.0)])
                    links.extend([(f"N{row}{column + 1}", here, 2, "road", 1.0)])
                if row < 1:
                    links.extend([(here, f"N{row + 1}{column}", 2, "road", 1.0)])
                    links.extend([(f"N{row + 1}{column}", here, 2, "road", 1.0)])
        links.extend([
            ("N00", "N12", 4, "express", 1.65),
            ("N12", "N00", 4, "express", 1.65),
            ("N02", "N10", 4, "express", 1.65),
            ("N10", "N02", 4, "express", 1.65),
        ])
    elif family == "transfer-rich":
        locations = ("O1", "O2", "H1", "H2", "D1", "D2")
        links = [
            ("O1", "H1", 2, "air", 0.75),
            ("O2", "H1", 2, "air", 0.75),
            ("O1", "H2", 2, "air", 0.75),
            ("O2", "H2", 2, "air", 0.75),
            ("H1", "D1", 2, "air", 0.75),
            ("H1", "D2", 2, "air", 0.75),
            ("H2", "D1", 2, "air", 0.75),
            ("H2", "D2", 2, "air", 0.75),
            ("O1", "H1", 3, "road", 1.10),
            ("O2", "H2", 3, "road", 1.10),
            ("H1", "D1", 3, "road", 1.10),
            ("H2", "D2", 3, "road", 1.10),
            ("H1", "H2", 1, "transfer", 0.30),
            ("H2", "H1", 1, "transfer", 0.30),
        ]
    else:
        raise ValueError(f"Unknown synthetic family: {family}")

    arcs: list[TimeArc] = []
    for location in locations:
        for time in range(horizon):
            arcs.append(
                TimeArc(
                    arc_id=f"wait:{location}:{time}",
                    from_node=TimeNode(location, time),
                    to_node=TimeNode(location, time + 1),
                    mode="wait",
                    cost_per_unit=0.02,
                )
            )
    for link_number, (origin, destination, duration, mode, cost) in enumerate(links):
        resource_id = f"{mode}:{origin}:{destination}"
        for departure in range(0, horizon - duration + 1):
            arcs.append(
                _travel_arc(
                    arc_id=f"{resource_id}:{departure}:{link_number}",
                    origin=origin,
                    destination=destination,
                    departure=departure,
                    duration=duration,
                    mode=mode,
                    cost=cost,
                    resource_id=resource_id,
                    resource_capacity=5.5 if mode == "air" else 7.0,
                    resource_deviation=1.5 if mode == "air" else 1.8,
                    resources=resources,
                )
            )
    return tuple(locations), tuple(arcs)


def generate_synthetic_instance(
    design: SyntheticDesign,
    *,
    apply_dominance: bool = True,
) -> NetworkInstance:
    rng = np.random.default_rng(design.seed)
    resources: dict[str, Resource] = {}
    topology = _topology(design.family, design.horizon, resources)
    locations = tuple(topology[0])  # type: ignore[index]
    arcs = tuple(topology[1])  # type: ignore[index]
    nodes = tuple(
        TimeNode(location, time)
        for location in locations
        for time in range(design.horizon + 1)
    )

    if design.family == "hub-and-spoke":
        pairs = [("A", "B"), ("B", "A"), ("A", "H"), ("H", "B")]
    elif design.family == "grid":
        pairs = [("N00", "N12"), ("N12", "N00"), ("N02", "N10"), ("N10", "N02")]
    else:
        pairs = [("O1", "D1"), ("O2", "D2"), ("O1", "D2"), ("O2", "D1")]
    demands: list[Demand] = []
    for index in range(design.demand_count):
        origin, destination = pairs[index % len(pairs)]
        quantity = float(rng.integers(2, 7))
        demands.append(
            Demand(
                demand_id=f"d{index:03d}",
                origin=origin,
                destination=destination,
                release_time=0,
                deadline=design.horizon,
                nominal_quantity=quantity,
                demand_deviation=0.20 * quantity,
                priority=1.0 + 0.1 * (index % 3),
            )
        )
    paths = enumerate_time_feasible_paths(
        nodes=nodes,
        arcs=arcs,
        demands=demands,
        max_paths_per_demand=180,
        apply_dominance=apply_dominance,
    )
    if not paths:
        raise ValueError(f"Synthetic design {design.family} generated no feasible paths")
    return NetworkInstance(
        nodes=nodes,
        arcs=arcs,
        demands=tuple(demands),
        resources=tuple(resources.values()),
        paths=paths,
        name=f"synthetic_{design.family}_{design.demand_count}_{design.seed}",
    )


def generate_synthetic_suite(
    families: Iterable[str] = ("hub-and-spoke", "grid", "transfer-rich"),
    *,
    demand_counts: Iterable[int] = (4, 8, 12),
    seed: int = 20260803,
) -> tuple[NetworkInstance, ...]:
    instances: list[NetworkInstance] = []
    for family_index, family in enumerate(families):
        for count_index, demand_count in enumerate(demand_counts):
            instances.append(
                generate_synthetic_instance(
                    SyntheticDesign(
                        family=family,
                        demand_count=demand_count,
                        horizon=8,
                        seed=seed + 100 * family_index + count_index,
                    )
                )
            )
    return tuple(instances)
