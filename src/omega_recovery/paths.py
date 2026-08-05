from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .types import Demand, NetworkInstance, Path, TimeArc, TimeNode


def enumerate_time_feasible_paths(
    *,
    nodes: Iterable[TimeNode],
    arcs: Iterable[TimeArc],
    demands: Iterable[Demand],
    max_paths_per_demand: int = 500,
    apply_dominance: bool = True,
) -> tuple[Path, ...]:
    """Enumerate chronological paths and retain a bounded candidate set.

    The time-expanded representation makes release-time and deadline checks
    explicit.  Waiting is represented by ordinary arcs, so a path may hold a
    commodity at an intermediate location before an alternative service.
    """

    del nodes  # Nodes are implicit in the arc endpoints; retaining the argument keeps the API explicit.
    arc_list = tuple(arcs)
    adjacency: dict[TimeNode, list[TimeArc]] = defaultdict(list)
    for arc in arc_list:
        if arc.to_node.time >= arc.from_node.time:
            adjacency[arc.from_node].append(arc)
    for outgoing in adjacency.values():
        outgoing.sort(key=lambda item: (item.to_node.time, item.cost_per_unit, item.arc_id))

    generated: list[Path] = []
    for demand in demands:
        paths: list[Path] = []
        start = TimeNode(demand.origin, demand.release_time)

        def walk(
            current: TimeNode,
            arc_path: tuple[TimeArc, ...],
            used_arc_ids: frozenset[str],
            cost: float,
            resources: dict[str, float],
            modes: tuple[str, ...],
        ) -> None:
            if len(paths) >= max_paths_per_demand:
                return
            if arc_path and current.location == demand.destination:
                if demand.release_time <= current.time <= demand.deadline:
                    paths.append(
                        Path(
                            path_id=f"{demand.demand_id}:p{len(paths)}",
                            demand_id=demand.demand_id,
                            arc_ids=tuple(arc.arc_id for arc in arc_path),
                            departure_time=demand.release_time,
                            arrival_time=current.time,
                            transport_cost=cost,
                            resource_usage=dict(resources),
                            modes=modes,
                        )
                    )
                return
            for arc in adjacency.get(current, ()):
                if arc.arc_id in used_arc_ids:
                    continue
                if arc.to_node.time > demand.deadline:
                    continue
                next_resources = dict(resources)
                for resource_id, amount in arc.resource_usage.items():
                    next_resources[resource_id] = next_resources.get(resource_id, 0.0) + amount
                walk(
                    arc.to_node,
                    arc_path + (arc,),
                    used_arc_ids | {arc.arc_id},
                    cost + arc.cost_per_unit,
                    next_resources,
                    modes + (arc.mode,),
                )

        walk(start, (), frozenset(), 0.0, {}, ())
        generated.extend(pareto_filter_paths(paths) if apply_dominance else paths)
    return tuple(generated)


def _dominates(left: Path, right: Path, resource_ids: set[str]) -> bool:
    if left.demand_id != right.demand_id:
        return False
    left_usage = {resource: float(left.resource_usage.get(resource, 0.0)) for resource in resource_ids}
    right_usage = {resource: float(right.resource_usage.get(resource, 0.0)) for resource in resource_ids}
    weakly_better = (
        left.arrival_time <= right.arrival_time
        and left.transport_cost <= right.transport_cost + 1e-12
        and all(left_usage[key] <= right_usage[key] + 1e-12 for key in resource_ids)
    )
    strictly_better = (
        left.arrival_time < right.arrival_time
        or left.transport_cost < right.transport_cost - 1e-12
        or any(left_usage[key] < right_usage[key] - 1e-12 for key in resource_ids)
    )
    return weakly_better and strictly_better


def pareto_filter_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Apply the multi-resource path dominance rule within each demand.

    A dominated path can be removed because it arrives later, costs more, and
    consumes at least as much of every shared resource.  The retained path
    identifiers remain stable within the input order, which makes experiment
    logs reproducible.
    """

    items = tuple(paths)
    resource_ids = {resource for path in items for resource in path.resource_usage}
    retained: list[Path] = []
    for candidate in items:
        if any(_dominates(other, candidate, resource_ids) for other in items if other is not candidate):
            continue
        retained.append(candidate)
    return tuple(retained)


def rebuild_with_dominance(instance: NetworkInstance) -> NetworkInstance:
    """Return a copy of an instance after safe path dominance pruning."""

    return NetworkInstance(
        nodes=instance.nodes,
        arcs=instance.arcs,
        demands=instance.demands,
        resources=instance.resources,
        paths=pareto_filter_paths(instance.paths),
        name=f"{instance.name}_dominance_pruned",
    )
