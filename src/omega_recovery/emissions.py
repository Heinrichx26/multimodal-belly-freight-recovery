from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path as FilePath
from statistics import median


ROOT = FilePath(__file__).resolve().parents[2]
OPENAP_FACTORS = ROOT / "data" / "emissions" / "openap_marginal_factors.csv"
EPA_TRUCK_FACTOR = ROOT / "data" / "emissions" / "epa_freight_truck_factor.csv"
MILE_TO_KM = 1.609344
SHORT_TON_TO_METRIC_TON = 0.90718474
ROAD_CIRCUITY = 1.18


@lru_cache(maxsize=1)
def _openap_rows() -> tuple[dict[str, float], ...]:
    with OPENAP_FACTORS.open(newline="", encoding="utf-8") as handle:
        return tuple(
            {
                "distance_miles": float(row["distance_miles"]),
                "factor": float(row["marginal_kgco2e_per_tonne_km"]),
            }
            for row in csv.DictReader(handle)
        )


@lru_cache(maxsize=1)
def _road_factor() -> float:
    with EPA_TRUCK_FACTOR.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    return float(row["kgco2e_per_short_ton_mile"])


def air_cost_per_short_ton(distance_miles: float) -> float:
    """Return incremental air CO2e for one recovered short ton."""

    if distance_miles <= 0:
        raise ValueError("Air distance must be positive")
    nearest_distance = min(
        (row["distance_miles"] for row in _openap_rows()),
        key=lambda value: abs(value - distance_miles),
    )
    factors = [
        row["factor"]
        for row in _openap_rows()
        if row["distance_miles"] == nearest_distance
    ]
    return float(median(factors) * distance_miles * MILE_TO_KM * SHORT_TON_TO_METRIC_TON)


def road_cost_per_short_ton(distance_miles: float) -> float:
    """Return incremental road CO2e for one recovered short ton."""

    if distance_miles <= 0:
        raise ValueError("Road distance must be positive")
    return float(_road_factor() * ROAD_CIRCUITY * distance_miles)


def cost_metadata() -> dict[str, str]:
    return {
        "air_source": "OpenAP marginal kg CO2e per tonne-km; nearest distance bin and median aircraft model factor",
        "ground_source": "EPA GHG Emission Factors Hub 2025 medium- and heavy-duty truck short ton-mile factor",
        "unit": "kg CO2e per recovered short ton",
    }
