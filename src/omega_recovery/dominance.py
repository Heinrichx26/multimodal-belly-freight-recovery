"""Certified path-reduction rules for divisible recovery flows.

The pairwise Pareto rule is inexpensive, while convex-combination dominance
can remove a path that is replaceable by a mixture of individually
non-dominating paths.  The latter is an optional preprocessing pass because
it solves one small linear feasibility problem for each candidate path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linprog

from .types import Path


@dataclass(frozen=True)
class ConvexDominanceCertificate:
    """A flow-mixture certificate for removing one path."""

    dominated_path_id: str
    weights: tuple[tuple[str, float], ...]
    aggregate_cost: float
    aggregate_resource_use: tuple[tuple[str, float], ...]


def find_convex_dominance_certificates(
    paths: Iterable[Path],
    *,
    tolerance: float = 1e-8,
    strict_tolerance: float = 1e-7,
) -> tuple[ConvexDominanceCertificate, ...]:
    """Find safe convex-combination dominance certificates.

    A candidate path is certified when a convex combination of other paths
    serving the same demand has no larger transport cost and no larger use of
    any shared resource, with at least one strict improvement.  Every path in
    the input is assumed to be time-feasible for the same demand and common
    delivery deadline.
    """

    items = tuple(paths)
    resource_ids = tuple(
        sorted({resource for path in items for resource in path.resource_usage})
    )
    by_demand: dict[str, list[Path]] = {}
    for path in items:
        by_demand.setdefault(path.demand_id, []).append(path)

    certificates: list[ConvexDominanceCertificate] = []
    for candidate in items:
        alternatives = [
            path
            for path in by_demand[candidate.demand_id]
            if path.path_id != candidate.path_id
        ]
        if not alternatives:
            continue

        matrix = np.asarray(
            [
                [float(path.transport_cost) for path in alternatives],
                *[
                    [float(path.resource_usage.get(resource, 0.0)) for path in alternatives]
                    for resource in resource_ids
                ],
            ],
            dtype=float,
        )
        right_hand_side = np.asarray(
            [
                float(candidate.transport_cost),
                *[
                    float(candidate.resource_usage.get(resource, 0.0))
                    for resource in resource_ids
                ],
            ],
            dtype=float,
        )
        result = linprog(
            np.zeros(len(alternatives), dtype=float),
            A_ub=matrix,
            b_ub=right_hand_side,
            A_eq=np.ones((1, len(alternatives)), dtype=float),
            b_eq=np.ones(1, dtype=float),
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not result.success or result.x is None:
            continue

        weights = np.asarray(result.x, dtype=float)
        aggregate = matrix @ weights
        if np.any(aggregate > right_hand_side + tolerance):
            continue
        strict = bool(
            float(candidate.transport_cost) - aggregate[0] > strict_tolerance
            or any(
                float(candidate.resource_usage.get(resource, 0.0)) - aggregate[index + 1]
                > strict_tolerance
                for index, resource in enumerate(resource_ids)
            )
        )
        if not strict:
            continue

        support = tuple(
            (path.path_id, float(weight))
            for path, weight in zip(alternatives, weights)
            if float(weight) > tolerance
        )
        certificates.append(
            ConvexDominanceCertificate(
                dominated_path_id=candidate.path_id,
                weights=support,
                aggregate_cost=float(aggregate[0]),
                aggregate_resource_use=tuple(
                    (resource, float(aggregate[index + 1]))
                    for index, resource in enumerate(resource_ids)
                ),
            )
        )
    return tuple(certificates)


def convex_dominance_filter_paths(
    paths: Iterable[Path],
    *,
    tolerance: float = 1e-8,
    strict_tolerance: float = 1e-7,
) -> tuple[Path, ...]:
    """Iteratively remove paths with certified convex-combination dominance."""

    filtered, _ = apply_convex_dominance(
        paths,
        tolerance=tolerance,
        strict_tolerance=strict_tolerance,
    )
    return filtered


def apply_convex_dominance(
    paths: Iterable[Path],
    *,
    tolerance: float = 1e-8,
    strict_tolerance: float = 1e-7,
) -> tuple[tuple[Path, ...], tuple[ConvexDominanceCertificate, ...]]:
    """Apply certificates one at a time and return the audit trail.

    Recomputing after every removal keeps each certificate supported by the
    currently retained set.  This makes the sequence of replacements an
    explicit finite proof that the final set preserves the divisible-flow
    feasible region and objective frontier.
    """

    current = tuple(paths)
    applied: list[ConvexDominanceCertificate] = []
    while True:
        certificates = find_convex_dominance_certificates(
            current,
            tolerance=tolerance,
            strict_tolerance=strict_tolerance,
        )
        if not certificates:
            break
        certificate = certificates[0]
        current = tuple(
            path
            for path in current
            if path.path_id != certificate.dominated_path_id
        )
        applied.append(certificate)
    return current, tuple(applied)
