from __future__ import annotations

import argparse
import json
import math
import warnings
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from openap import FlightGenerator, FuelFlow, prop
except ModuleNotFoundError:
    FlightGenerator = None
    FuelFlow = None
    prop = None
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "trd_multimodal_recovery"
EPA_WORKBOOK = DATA / "emissions" / "epa_ghg_emission_factors_hub_2025.xlsx"
OPENAP_FACTOR_CACHE = DATA / "emissions" / "openap_marginal_factors.csv"

LB_PER_SHORT_TON = 2000.0
SHORT_TON_MILE_TO_TONNE_KM = 0.90718474 * 1.609344
MILE_TO_KM = 1.609344
JET_FUEL_CO2_KG_PER_KG = 3.160

PASSENGER_MASS_LB = 220.0
CAPACITY_AVAILABILITY = 0.50
ROAD_CIRCUITY = 1.18
ROAD_SPEED_MPH = 55.0
ROAD_TERMINAL_HOURS = 2.0

DEADLINES = (12, 24, 48)
RECOVERY_TARGETS = (0.80, 0.95, 1.00)
REGIMES = (
    "same_carrier_air",
    "coordinated_air",
    "same_carrier_air_ground",
    "coordinated_air_ground",
)

OPENAP_MODELS = ("e170", "e190", "a319", "a320", "a321", "b752", "b763")
DISTANCE_GRID_MILES = (100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000)


@dataclass(frozen=True)
class EmissionFactors:
    truck_kgco2e_per_tonne_km: float
    aircraft_kgco2e_per_tonne_km: float
    aircraft_co2e_to_co2_ratio: float
    methane_gwp: float
    nitrous_oxide_gwp: float


def parse_months(text: str) -> list[int]:
    if text.strip().lower() in {"all", "1-12", "full_year"}:
        return list(range(1, 13))
    months: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            start, end = (int(x) for x in part.split("-", 1))
            months.extend(range(start, end + 1))
        else:
            months.append(int(part))
    months = sorted(set(months))
    if not months or any(month < 1 or month > 12 for month in months):
        raise ValueError(f"Invalid month specification: {text}")
    return months


def prior_period(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def next_period(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def read_zip_csv(path: Path, usecols: list[str], target: str | None = None) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size < 1024:
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if target:
            matches = [name for name in names if name.endswith(target)]
        else:
            matches = [name for name in names if "documentation" not in name.lower()]
        if not matches:
            raise RuntimeError(f"No data CSV found in {path}")
        with archive.open(matches[0]) as handle:
            return pd.read_csv(handle, usecols=lambda name: name in usecols, low_memory=False)


def read_epa_factors(path: Path = EPA_WORKBOOK) -> EmissionFactors:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    methane_gwp = float(sheet.cell(8, 4).value)
    nitrous_oxide_gwp = float(sheet.cell(9, 4).value)

    rows: dict[str, tuple[float, float, float, str]] = {}
    for row in sheet.iter_rows(min_row=421, max_row=428, values_only=True):
        vehicle = row[2]
        if vehicle and isinstance(row[3], (int, float)):
            rows[str(vehicle)] = (float(row[3]), float(row[4]), float(row[5]), str(row[6]))

    truck = rows["Medium- and Heavy-Duty TruckC"]
    aircraft = rows["Aircraft"]
    truck_short_ton_mile = truck[0] + truck[1] / 1000 * methane_gwp + truck[2] / 1000 * nitrous_oxide_gwp
    air_short_ton_mile = (
        aircraft[0] + aircraft[1] / 1000 * methane_gwp + aircraft[2] / 1000 * nitrous_oxide_gwp
    )
    return EmissionFactors(
        truck_kgco2e_per_tonne_km=truck_short_ton_mile / SHORT_TON_MILE_TO_TONNE_KM,
        aircraft_kgco2e_per_tonne_km=air_short_ton_mile / SHORT_TON_MILE_TO_TONNE_KM,
        aircraft_co2e_to_co2_ratio=air_short_ton_mile / aircraft[0],
        methane_gwp=methane_gwp,
        nitrous_oxide_gwp=nitrous_oxide_gwp,
    )


def model_for_seats(seats: float) -> str:
    if seats <= 80:
        return "e170"
    if seats <= 115:
        return "e190"
    if seats <= 145:
        return "a319"
    if seats <= 180:
        return "a320"
    if seats <= 220:
        return "a321"
    if seats <= 280:
        return "b752"
    return "b763"


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Return a weighted empirical quantile without expanding observations."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must lie between 0 and 1")
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not valid.any():
        return float("nan")
    values = values[valid]
    weights = weights[valid]
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cutoff = quantile * cumulative[-1]
    return float(values[np.searchsorted(cumulative, cutoff, side="left")])


def cruise_altitude(distance_miles: float) -> int:
    if distance_miles < 250:
        return 18000
    if distance_miles < 500:
        return 25000
    if distance_miles < 900:
        return 30000
    return 35000


def openap_marginal_factor(model: str, distance_miles: float, co2e_ratio: float) -> dict[str, float | str]:
    altitude = cruise_altitude(distance_miles)
    generator = FlightGenerator(model, use_synonym=True)
    base_profile = generator.complete(dt=30, range_cr=0, alt_cr=altitude)
    target_metres = distance_miles * MILE_TO_KM * 1000
    noncruise_metres = float(base_profile["s"].iloc[-1])
    cruise_metres = max(0.0, target_metres - noncruise_metres)
    trajectory = generator.complete(dt=30, range_cr=cruise_metres, alt_cr=altitude)
    airborne = trajectory[(trajectory["altitude"] > 1000) & (trajectory["groundspeed"] > 120)].copy()
    if airborne.empty:
        raise RuntimeError(f"OpenAP produced no airborne trajectory for {model} at {distance_miles} miles")

    aircraft = prop.aircraft(model)
    base_mass = 0.82 * float(aircraft["mtow"])
    fuel_flow = FuelFlow(model, use_synonym=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        flow_base = np.asarray(
            fuel_flow.enroute(base_mass, airborne.groundspeed, airborne.altitude, airborne.vertical_rate),
            dtype=float,
        )
        flow_plus = np.asarray(
            fuel_flow.enroute(base_mass + 1000.0, airborne.groundspeed, airborne.altitude, airborne.vertical_rate),
            dtype=float,
        )
    valid = np.isfinite(flow_base) & np.isfinite(flow_plus)
    if valid.sum() < 2:
        raise RuntimeError(f"OpenAP fuel flow is invalid for {model} at {distance_miles} miles")
    seconds = airborne.loc[valid, "t"].to_numpy(dtype=float)
    burn_base = float(np.trapezoid(flow_base[valid], seconds))
    burn_plus = float(np.trapezoid(flow_plus[valid], seconds))
    marginal_fuel = max(0.0, burn_plus - burn_base)
    tonne_km = max(distance_miles * MILE_TO_KM, 1.0)
    marginal_factor = marginal_fuel * JET_FUEL_CO2_KG_PER_KG * co2e_ratio / tonne_km
    return {
        "model": model,
        "distance_miles": float(distance_miles),
        "altitude_ft": float(altitude),
        "profile_distance_km": float(trajectory["s"].iloc[-1] / 1000),
        "base_mass_kg": base_mass,
        "base_fuel_kg": burn_base,
        "marginal_fuel_kg_per_tonne": marginal_fuel,
        "marginal_kgco2e_per_tonne_km": marginal_factor,
    }


def build_openap_factor_grid(factors: EmissionFactors, refresh: bool = False) -> pd.DataFrame:
    if OPENAP_FACTOR_CACHE.exists() and not refresh:
        cached = pd.read_csv(OPENAP_FACTOR_CACHE)
        expected = len(OPENAP_MODELS) * len(DISTANCE_GRID_MILES)
        if len(cached) == expected:
            return cached
    if FlightGenerator is None or FuelFlow is None or prop is None:
        raise ImportError(
            "OpenAP is required to regenerate the emission-factor cache; "
            "the existing cache is incomplete or refresh was requested."
        )
    rows = []
    for model in OPENAP_MODELS:
        for distance in DISTANCE_GRID_MILES:
            rows.append(openap_marginal_factor(model, distance, factors.aircraft_co2e_to_co2_ratio))
    frame = pd.DataFrame(rows)
    OPENAP_FACTOR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OPENAP_FACTOR_CACHE, index=False)
    return frame


def interpolate_openap_factor(grid: pd.DataFrame, model: str, distance_miles: float) -> float:
    subset = grid[grid["model"] == model].sort_values("distance_miles")
    return float(
        np.interp(
            distance_miles,
            subset["distance_miles"].to_numpy(),
            subset["marginal_kgco2e_per_tonne_km"].to_numpy(),
        )
    )


def read_t100_service(
    year: int,
    month: int,
    grid: pd.DataFrame,
    passenger_mass_lb: float = PASSENGER_MASS_LB,
    capacity_availability: float = CAPACITY_AVAILABILITY,
    aircraft_type_capacity_quantile: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = DATA / "bts_t100_domestic_segment" / f"t100_domestic_segment_all_carriers_{year}_{month:02d}.zip"
    columns = [
        "UNIQUE_CARRIER",
        "ORIGIN",
        "DEST",
        "DEPARTURES_PERFORMED",
        "PAYLOAD",
        "SEATS",
        "PASSENGERS",
        "FREIGHT",
        "MAIL",
        "DISTANCE",
        "AIR_TIME",
        "AIRCRAFT_CONFIG",
        "AIRCRAFT_GROUP",
        "AIRCRAFT_TYPE",
    ]
    raw = read_zip_csv(path, columns, "T_T100D_SEGMENT_ALL_CARRIER.csv")
    numeric = [
        "DEPARTURES_PERFORMED",
        "PAYLOAD",
        "SEATS",
        "PASSENGERS",
        "FREIGHT",
        "MAIL",
        "DISTANCE",
        "AIR_TIME",
        "AIRCRAFT_CONFIG",
        "AIRCRAFT_GROUP",
        "AIRCRAFT_TYPE",
    ]
    for column in numeric:
        raw[column] = pd.to_numeric(raw[column], errors="coerce").fillna(0.0)
    raw["cargo_lb"] = raw["FREIGHT"] + raw["MAIL"]
    raw["passenger_service"] = (
        (raw["SEATS"] > 0) | (raw["PASSENGERS"] > 0) | (raw["AIRCRAFT_CONFIG"] == 1)
    )
    raw["freighter_service"] = (raw["AIRCRAFT_CONFIG"] == 2) | (
        (~raw["passenger_service"]) & (raw["cargo_lb"] > 0)
    )

    passenger = raw[raw["passenger_service"] & (raw["DEPARTURES_PERFORMED"] > 0)].copy()
    passenger["distance_departures"] = passenger["DISTANCE"] * passenger["DEPARTURES_PERFORMED"]
    passenger["airtime_departures"] = passenger["AIR_TIME"]
    keys = ["UNIQUE_CARRIER", "ORIGIN", "DEST"]
    service = (
        passenger.groupby(keys, as_index=False)
        .agg(
            departures=("DEPARTURES_PERFORMED", "sum"),
            payload_lb=("PAYLOAD", "sum"),
            seats=("SEATS", "sum"),
            passengers=("PASSENGERS", "sum"),
            cargo_lb=("cargo_lb", "sum"),
            freight_lb=("FREIGHT", "sum"),
            mail_lb=("MAIL", "sum"),
            distance_departures=("distance_departures", "sum"),
            air_time_minutes=("AIR_TIME", "sum"),
        )
    )
    denominator = service["departures"].replace(0, np.nan)
    service["payload_lb_per_departure"] = service["payload_lb"] / denominator
    service["seats_per_departure"] = service["seats"] / denominator
    service["passengers_per_departure"] = service["passengers"] / denominator
    service["cargo_lb_per_departure"] = service["cargo_lb"] / denominator
    service["freight_lb_per_departure"] = service["freight_lb"] / denominator
    service["mail_lb_per_departure"] = service["mail_lb"] / denominator
    service["distance_miles"] = service["distance_departures"] / denominator
    service["raw_residual_payload_lb"] = (
        service["payload_lb_per_departure"]
        - passenger_mass_lb * service["passengers_per_departure"]
        - service["cargo_lb_per_departure"]
    )
    service["residual_payload_lb"] = service["raw_residual_payload_lb"].clip(lower=0)
    service["usable_residual_tons"] = (
        service["residual_payload_lb"] * capacity_availability / LB_PER_SHORT_TON
    )
    service["openap_model"] = service["seats_per_departure"].map(model_for_seats)
    service["marginal_kgco2e_per_tonne_km"] = [
        interpolate_openap_factor(grid, model, distance)
        for model, distance in zip(service["openap_model"], service["distance_miles"])
    ]

    if aircraft_type_capacity_quantile is not None:
        if not 0.0 <= aircraft_type_capacity_quantile <= 1.0:
            raise ValueError("aircraft_type_capacity_quantile must lie between 0 and 1")
        passenger["type_departures"] = passenger["DEPARTURES_PERFORMED"].clip(lower=0.0)
        passenger["type_payload_per_departure_lb"] = (
            passenger["PAYLOAD"] / passenger["type_departures"].replace(0.0, np.nan)
        )
        passenger["type_passengers_per_departure"] = (
            passenger["PASSENGERS"] / passenger["type_departures"].replace(0.0, np.nan)
        )
        passenger["type_cargo_per_departure_lb"] = (
            passenger["cargo_lb"] / passenger["type_departures"].replace(0.0, np.nan)
        )
        passenger["type_residual_per_departure_lb"] = (
            passenger["type_payload_per_departure_lb"]
            - passenger_mass_lb * passenger["type_passengers_per_departure"]
            - passenger["type_cargo_per_departure_lb"]
        ).clip(lower=0.0)
        passenger["type_seats_per_departure"] = (
            passenger["SEATS"] / passenger["type_departures"].replace(0.0, np.nan)
        )
        passenger["type_openap_model"] = passenger["type_seats_per_departure"].map(model_for_seats)
        passenger["type_marginal_factor"] = [
            interpolate_openap_factor(grid, model, distance)
            for model, distance in zip(
                passenger["type_openap_model"], passenger["DISTANCE"]
            )
        ]
        type_rows: list[dict[str, object]] = []
        for key, group in passenger.groupby(keys, sort=False):
            departures = group["type_departures"].to_numpy(dtype=float)
            residual = group["type_residual_per_departure_lb"].to_numpy(dtype=float)
            factors = group["type_marginal_factor"].to_numpy(dtype=float)
            record = dict(zip(keys, key))
            record.update(
                {
                    "aircraft_type_count": int(group["AIRCRAFT_TYPE"].nunique()),
                    "type_residual_p25_lb_per_departure": weighted_quantile(
                        residual, departures, 0.25
                    ),
                    "type_residual_p50_lb_per_departure": weighted_quantile(
                        residual, departures, 0.50
                    ),
                    "type_residual_p75_lb_per_departure": weighted_quantile(
                        residual, departures, 0.75
                    ),
                    "type_weighted_marginal_factor": float(
                        np.average(factors, weights=departures)
                    ),
                    "type_departures": float(departures.sum()),
                }
            )
            type_rows.append(record)
        type_summary = pd.DataFrame(type_rows)
        service = service.merge(type_summary, on=keys, how="left")
        quantile_column = {
            0.25: "type_residual_p25_lb_per_departure",
            0.50: "type_residual_p50_lb_per_departure",
            0.75: "type_residual_p75_lb_per_departure",
        }.get(round(aircraft_type_capacity_quantile, 2))
        if quantile_column is None:
            quantile_column = "type_residual_p25_lb_per_departure"
            values = []
            for row in service.itertuples(index=False):
                group_values = passenger[
                    (passenger["UNIQUE_CARRIER"] == row.UNIQUE_CARRIER)
                    & (passenger["ORIGIN"] == row.ORIGIN)
                    & (passenger["DEST"] == row.DEST)
                ]
                values.append(
                    weighted_quantile(
                        group_values["type_residual_per_departure_lb"].to_numpy(float),
                        group_values["type_departures"].to_numpy(float),
                        aircraft_type_capacity_quantile,
                    )
                )
            service["type_residual_custom_quantile_lb_per_departure"] = values
            quantile_column = "type_residual_custom_quantile_lb_per_departure"
        service["route_average_residual_payload_lb"] = service["residual_payload_lb"]
        type_capacity = service[quantile_column].fillna(service["residual_payload_lb"])
        service["type_aware_residual_payload_lb"] = type_capacity.clip(lower=0.0)
        service["residual_payload_lb"] = service["type_aware_residual_payload_lb"]
        service["usable_residual_tons"] = (
            service["residual_payload_lb"] * capacity_availability / LB_PER_SHORT_TON
        )
        service["marginal_kgco2e_per_tonne_km"] = service[
            "type_weighted_marginal_factor"
        ].fillna(service["marginal_kgco2e_per_tonne_km"])
        service["aircraft_type_capacity_quantile"] = aircraft_type_capacity_quantile
    service["source_year"] = year
    service["source_month"] = month

    freighter = raw[raw["freighter_service"] & (raw["DEPARTURES_PERFORMED"] > 0)].copy()
    freighter["distance_departures"] = freighter["DISTANCE"] * freighter["DEPARTURES_PERFORMED"]
    freighter_od = (
        freighter.groupby(["ORIGIN", "DEST"], as_index=False)
        .agg(
            freighter_departures=("DEPARTURES_PERFORMED", "sum"),
            freighter_cargo_lb=("cargo_lb", "sum"),
            distance_departures=("distance_departures", "sum"),
        )
    )
    freighter_od["distance_miles"] = freighter_od["distance_departures"] / freighter_od[
        "freighter_departures"
    ].replace(0, np.nan)
    freighter_od["expected_wait_hours"] = 0.5 * 30.4375 * 24 / freighter_od["freighter_departures"].clip(lower=1)
    return service, freighter_od


def scheduled_datetime(frame: pd.DataFrame) -> pd.Series:
    time_value = pd.to_numeric(frame["CRSDepTime"], errors="coerce").fillna(0).astype(int)
    hours = time_value // 100
    minutes = time_value % 100
    day_offset = (hours >= 24).astype(int)
    hours = hours % 24
    return (
        pd.to_datetime(frame["FlightDate"], errors="coerce")
        + pd.to_timedelta(day_offset, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
    )


def read_ontime(year: int, month: int) -> pd.DataFrame:
    path = DATA / "bts_on_time" / f"bts_on_time_{year}_{month:02d}.zip"
    columns = [
        "FlightDate",
        "Reporting_Airline",
        "Origin",
        "Dest",
        "CRSDepTime",
        "CRSElapsedTime",
        "Cancelled",
        "Diverted",
        "DepDelayMinutes",
        "ArrDelayMinutes",
        "Distance",
        "CancellationCode",
    ]
    frame = read_zip_csv(path, columns)
    frame = frame.rename(
        columns={"Reporting_Airline": "UNIQUE_CARRIER", "Origin": "ORIGIN", "Dest": "DEST"}
    )
    required = {"UNIQUE_CARRIER", "ORIGIN", "DEST", "FlightDate", "CRSDepTime"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"On-Time input is missing required columns: {sorted(missing)}")
    for column in [
        "Cancelled",
        "Diverted",
        "DepDelayMinutes",
        "ArrDelayMinutes",
        "Distance",
        "CRSDepTime",
        "CRSElapsedTime",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["FlightDate"] = pd.to_datetime(frame["FlightDate"], errors="coerce")
    frame["scheduled_departure"] = scheduled_datetime(frame)
    frame["scheduled_arrival"] = frame["scheduled_departure"] + pd.to_timedelta(
        frame["CRSElapsedTime"].clip(lower=0), unit="m"
    )
    frame["operated"] = (frame["Cancelled"] <= 0) & (frame["Diverted"] <= 0)
    frame["YEAR"] = year
    frame["MONTH"] = month
    return frame


def load_schedule_window(
    year: int,
    month: int,
    include_following: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    current = read_ontime(year, month)
    if not include_following:
        return current, current.copy()
    next_year, next_month = next_period(year, month)
    next_path = DATA / "bts_on_time" / f"bts_on_time_{next_year}_{next_month:02d}.zip"
    if next_path.exists() and next_path.stat().st_size > 1024:
        following = read_ontime(next_year, next_month)
        following = following[following["FlightDate"] <= following["FlightDate"].min() + pd.Timedelta(days=2)]
        candidates = pd.concat([current, following], ignore_index=True)
    else:
        candidates = current.copy()
    return current, candidates


def attach_prior_service(flights: pd.DataFrame, service: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "UNIQUE_CARRIER",
        "ORIGIN",
        "DEST",
        "cargo_lb_per_departure",
        "freight_lb_per_departure",
        "mail_lb_per_departure",
        "usable_residual_tons",
        "distance_miles",
        "openap_model",
        "marginal_kgco2e_per_tonne_km",
    ]
    return flights.merge(service[columns], on=["UNIQUE_CARRIER", "ORIGIN", "DEST"], how="left")


def build_episode_tables(current: pd.DataFrame, service: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    attached = attach_prior_service(current, service)
    cancelled = attached[(attached["Cancelled"] > 0) & (attached["cargo_lb_per_departure"] > 0)].copy()
    cancelled["demand_tons"] = cancelled["cargo_lb_per_departure"] / LB_PER_SHORT_TON
    cancelled["air_distance_miles"] = cancelled["distance_miles"].fillna(cancelled["Distance"])
    cancelled["air_distance_km"] = cancelled["air_distance_miles"] * MILE_TO_KM
    cancelled["normal_belly_kgco2e"] = (
        cancelled["demand_tons"]
        * 0.90718474
        * cancelled["air_distance_km"]
        * cancelled["marginal_kgco2e_per_tonne_km"]
    )

    carrier_day = (
        cancelled.groupby(["FlightDate", "ORIGIN", "DEST", "UNIQUE_CARRIER"], as_index=False)
        .agg(
            carrier_demand_tons=("demand_tons", "sum"),
            carrier_normal_belly_kgco2e=("normal_belly_kgco2e", "sum"),
            carrier_cancelled_flights=("Cancelled", "size"),
        )
    )
    episodes = (
        cancelled.groupby(["FlightDate", "ORIGIN", "DEST"], as_index=False)
        .agg(
            episode_time=("scheduled_departure", "max"),
            demand_tons=("demand_tons", "sum"),
            normal_belly_kgco2e=("normal_belly_kgco2e", "sum"),
            cancelled_flights=("Cancelled", "size"),
            air_distance_miles=("air_distance_miles", "median"),
        )
    )
    return episodes, carrier_day


def build_candidate_index(candidates: pd.DataFrame, service: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    operated = attach_prior_service(candidates[candidates["operated"]].copy(), service)
    operated = operated[
        (operated["usable_residual_tons"] > 0)
        & operated["scheduled_departure"].notna()
        & operated["marginal_kgco2e_per_tonne_km"].notna()
    ].copy()
    index: dict[tuple[str, str], pd.DataFrame] = {}
    for key, group in operated.groupby(["ORIGIN", "DEST"]):
        index[key] = group.sort_values("scheduled_departure")[
            [
                "scheduled_departure",
                "UNIQUE_CARRIER",
                "usable_residual_tons",
                "marginal_kgco2e_per_tonne_km",
            ]
        ].reset_index(drop=True)
    return index


def allocate_min_emissions(options: list[tuple[float, float, str]], target_tons: float) -> tuple[float, float, str]:
    remaining = max(target_tons, 0.0)
    emissions = 0.0
    recovered = 0.0
    used: defaultdict[str, float] = defaultdict(float)
    for kg_per_short_ton, capacity_tons, mode in sorted(options, key=lambda value: value[0]):
        if remaining <= 1e-12:
            break
        allocation = min(max(capacity_tons, 0.0), remaining)
        if allocation <= 0:
            continue
        emissions += allocation * kg_per_short_ton
        recovered += allocation
        remaining -= allocation
        used[mode] += allocation
    mode_mix = ";".join(f"{mode}:{tons:.6f}" for mode, tons in sorted(used.items()))
    return emissions, recovered, mode_mix


def candidate_options(
    episode: pd.Series,
    candidate_index: dict[tuple[str, str], pd.DataFrame],
    carrier_demand: pd.DataFrame,
    deadline_hours: int,
    coordinated: bool,
) -> list[tuple[float, float, str]]:
    key = (str(episode.ORIGIN), str(episode.DEST))
    route_candidates = candidate_index.get(key)
    if route_candidates is None or route_candidates.empty:
        return []
    start = pd.Timestamp(episode.episode_time)
    end = start + pd.Timedelta(hours=deadline_hours)
    available = route_candidates[
        (route_candidates["scheduled_departure"] > start)
        & (route_candidates["scheduled_departure"] <= end)
    ]
    if available.empty:
        return []
    distance_km = float(episode.air_distance_miles) * MILE_TO_KM
    options: list[tuple[float, float, str]] = []
    if coordinated:
        for row in available.itertuples(index=False):
            kg_per_short_ton = float(row.marginal_kgco2e_per_tonne_km) * 0.90718474 * distance_km
            options.append((kg_per_short_ton, float(row.usable_residual_tons), "belly_coordinated"))
        return options

    demand_by_carrier = carrier_demand.set_index("UNIQUE_CARRIER")["carrier_demand_tons"].to_dict()
    for carrier, carrier_flights in available.groupby("UNIQUE_CARRIER"):
        carrier_limit = float(demand_by_carrier.get(carrier, 0.0))
        if carrier_limit <= 0:
            continue
        remaining = carrier_limit
        for row in carrier_flights.sort_values("marginal_kgco2e_per_tonne_km").itertuples(index=False):
            capacity = min(float(row.usable_residual_tons), remaining)
            if capacity <= 0:
                continue
            kg_per_short_ton = float(row.marginal_kgco2e_per_tonne_km) * 0.90718474 * distance_km
            options.append((kg_per_short_ton, capacity, "belly_same_carrier"))
            remaining -= capacity
            if remaining <= 1e-12:
                break
    return options


def road_option(episode: pd.Series, deadline_hours: int, factors: EmissionFactors) -> tuple[float, float, str] | None:
    road_distance_miles = float(episode.air_distance_miles) * ROAD_CIRCUITY
    road_hours = ROAD_TERMINAL_HOURS + road_distance_miles / ROAD_SPEED_MPH
    if road_hours > deadline_hours:
        return None
    road_tonne_km = road_distance_miles * MILE_TO_KM * 0.90718474
    kg_per_short_ton = factors.truck_kgco2e_per_tonne_km * road_tonne_km
    return kg_per_short_ton, float(episode.demand_tons), "road"


def run_episode_frontiers(
    episodes: pd.DataFrame,
    carrier_day: pd.DataFrame,
    candidate_index: dict[tuple[str, str], pd.DataFrame],
    factors: EmissionFactors,
    year: int,
    month: int,
) -> pd.DataFrame:
    carrier_groups = {
        key: group
        for key, group in carrier_day.groupby(["FlightDate", "ORIGIN", "DEST"])
    }
    rows: list[dict[str, object]] = []
    for episode in episodes.itertuples(index=False):
        episode_series = pd.Series(episode._asdict())
        key = (episode.FlightDate, episode.ORIGIN, episode.DEST)
        demand_by_carrier = carrier_groups.get(key, pd.DataFrame())
        air_tonne_km = float(episode.air_distance_miles) * MILE_TO_KM * 0.90718474
        road_tonne_km = float(episode.air_distance_miles) * ROAD_CIRCUITY * MILE_TO_KM * 0.90718474
        air_reference = float(episode.demand_tons) * factors.aircraft_kgco2e_per_tonne_km * air_tonne_km
        road_reference = float(episode.demand_tons) * factors.truck_kgco2e_per_tonne_km * road_tonne_km
        normal_belly = float(episode.normal_belly_kgco2e)
        for deadline in DEADLINES:
            same_options = candidate_options(
                episode_series, candidate_index, demand_by_carrier, deadline, coordinated=False
            )
            coordinated_options = candidate_options(
                episode_series, candidate_index, demand_by_carrier, deadline, coordinated=True
            )
            road = road_option(episode_series, deadline, factors)
            for regime in REGIMES:
                coordinated = regime.startswith("coordinated")
                ground = regime.endswith("ground")
                options = list(coordinated_options if coordinated else same_options)
                if ground and road is not None:
                    options.append(road)
                for recovery_target in RECOVERY_TARGETS:
                    target_tons = recovery_target * float(episode.demand_tons)
                    emissions, recovered, mode_mix = allocate_min_emissions(options, target_tons)
                    feasible = recovered >= target_tons - 1e-8
                    target_air_reference = air_reference * recovery_target
                    target_road_reference = road_reference * recovery_target
                    target_normal_belly = normal_belly * recovery_target
                    air_advantage_normal = target_air_reference - target_normal_belly
                    road_advantage_normal = target_road_reference - target_normal_belly
                    air_advantage_recovery = target_air_reference - emissions if feasible else np.nan
                    road_advantage_recovery = target_road_reference - emissions if feasible else np.nan
                    rows.append(
                        {
                            "year": year,
                            "month": month,
                            "flight_date": episode.FlightDate,
                            "origin": episode.ORIGIN,
                            "dest": episode.DEST,
                            "episode_time": episode.episode_time,
                            "cancelled_flights": int(episode.cancelled_flights),
                            "demand_short_tons": float(episode.demand_tons),
                            "air_distance_miles": float(episode.air_distance_miles),
                            "road_distance_miles": float(episode.air_distance_miles) * ROAD_CIRCUITY,
                            "deadline_hours": deadline,
                            "recovery_target": recovery_target,
                            "regime": regime,
                            "target_short_tons": target_tons,
                            "recovered_short_tons": recovered,
                            "feasible": feasible,
                            "recovery_kgco2e": emissions if feasible else np.nan,
                            "normal_belly_kgco2e": target_normal_belly,
                            "air_reference_kgco2e": target_air_reference,
                            "road_reference_kgco2e": target_road_reference,
                            "air_advantage_normal_kgco2e": air_advantage_normal,
                            "road_advantage_normal_kgco2e": road_advantage_normal,
                            "air_advantage_recovery_kgco2e": air_advantage_recovery,
                            "road_advantage_recovery_kgco2e": road_advantage_recovery,
                            "air_advantage_survival": (
                                air_advantage_recovery / air_advantage_normal
                                if feasible and air_advantage_normal > 0
                                else np.nan
                            ),
                            "road_advantage_survival": (
                                road_advantage_recovery / road_advantage_normal
                                if feasible and road_advantage_normal > 0
                                else np.nan
                            ),
                            "mode_mix": mode_mix,
                        }
                    )
    return pd.DataFrame(rows)


def summarize_frontiers(detail: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["year", "month", "deadline_hours", "recovery_target", "regime"]
    rows = []
    for key, group in detail.groupby(group_columns):
        feasible = group[group["feasible"]].copy()
        demand = float(group["demand_short_tons"].sum())
        feasible_demand = float(feasible["demand_short_tons"].sum())
        recovery_emissions = float(feasible["recovery_kgco2e"].sum())
        normal_belly = float(feasible["normal_belly_kgco2e"].sum())
        air_reference = float(feasible["air_reference_kgco2e"].sum())
        road_reference = float(feasible["road_reference_kgco2e"].sum())
        air_normal_advantage = air_reference - normal_belly
        road_normal_advantage = road_reference - normal_belly
        rows.append(
            {
                **dict(zip(group_columns, key)),
                "episodes": len(group),
                "feasible_episodes": len(feasible),
                "demand_short_tons": demand,
                "feasible_demand_share": feasible_demand / demand if demand else np.nan,
                "recovery_kgco2e": recovery_emissions,
                "kgco2e_per_recovered_short_ton": (
                    recovery_emissions / feasible["recovered_short_tons"].sum() if len(feasible) else np.nan
                ),
                "air_advantage_normal_kgco2e": air_normal_advantage,
                "air_advantage_recovery_kgco2e": air_reference - recovery_emissions,
                "air_advantage_survival": (
                    (air_reference - recovery_emissions) / air_normal_advantage
                    if air_normal_advantage > 0
                    else np.nan
                ),
                "road_advantage_normal_kgco2e": road_normal_advantage,
                "road_advantage_recovery_kgco2e": road_reference - recovery_emissions,
                "road_advantage_survival": (
                    (road_reference - recovery_emissions) / road_normal_advantage
                    if road_normal_advantage > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_smoke(
    episodes: pd.DataFrame,
    service: pd.DataFrame,
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    factors: EmissionFactors,
) -> dict[str, object]:
    focus = summary[
        (summary["deadline_hours"] == 24)
        & (summary["recovery_target"] == 0.95)
    ].set_index("regime")
    coordinated = focus.loc["coordinated_air_ground"] if "coordinated_air_ground" in focus.index else None
    same_air = focus.loc["same_carrier_air"] if "same_carrier_air" in focus.index else None
    positive_air_advantage = float(
        (episodes["normal_belly_kgco2e"] < (
            episodes["demand_tons"]
            * episodes["air_distance_miles"]
            * MILE_TO_KM
            * 0.90718474
            * factors.aircraft_kgco2e_per_tonne_km
        )).mean()
    )
    checks = {
        "episodes_at_least_500": len(episodes) >= 500,
        "service_payload_coverage_at_least_95pct": float((service["payload_lb_per_departure"] > 0).mean()) >= 0.95,
        "positive_air_reference_advantage_at_least_80pct": positive_air_advantage >= 0.80,
        "coordinated_air_ground_feasible_demand_at_least_80pct": (
            bool(coordinated is not None and coordinated.feasible_demand_share >= 0.80)
        ),
        "coordination_improves_feasibility_over_same_air": (
            bool(
                coordinated is not None
                and same_air is not None
                and coordinated.feasible_demand_share > same_air.feasible_demand_share + 0.01
            )
        ),
        "recovery_changes_air_advantage": (
            bool(
                coordinated is not None
                and np.isfinite(coordinated.air_advantage_survival)
                and abs(coordinated.air_advantage_survival - 1.0) >= 0.02
            )
        ),
    }
    return {
        "usable": all(checks.values()),
        "checks": checks,
        "episode_count": len(episodes),
        "expected_displaced_short_tons": float(episodes["demand_tons"].sum()),
        "positive_air_reference_advantage_share": positive_air_advantage,
        "focus_24h_95pct": focus.reset_index().to_dict(orient="records"),
    }


def run_month(
    year: int,
    month: int,
    factors: EmissionFactors,
    grid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source_year, source_month = prior_period(year, month)
    service, freighter = read_t100_service(source_year, source_month, grid)
    current, schedule = load_schedule_window(year, month)
    episodes, carrier_day = build_episode_tables(current, service)
    candidate_index = build_candidate_index(schedule, service)
    detail = run_episode_frontiers(episodes, carrier_day, candidate_index, factors, year, month)
    detail["freighter_data_source_year"] = source_year
    detail["freighter_data_source_month"] = source_month
    return service, freighter, episodes, detail


def write_methodology_manifest(
    path: Path,
    factors: EmissionFactors,
    months: list[int],
    smoke: dict[str, object] | None,
) -> None:
    payload = {
        "analysis_year": 2025,
        "months": months,
        "demand_information_set": "prior-month BTS T-100 passenger-service freight and mail per performed departure",
        "event_unit": "ordered-airport-pair day with one or more passenger-flight cancellations",
        "passenger_mass_lb": PASSENGER_MASS_LB,
        "capacity_availability_fraction": CAPACITY_AVAILABILITY,
        "road_circuity": ROAD_CIRCUITY,
        "road_speed_mph": ROAD_SPEED_MPH,
        "road_terminal_hours": ROAD_TERMINAL_HOURS,
        "deadlines_hours": DEADLINES,
        "recovery_targets": RECOVERY_TARGETS,
        "epa_truck_kgco2e_per_tonne_km": factors.truck_kgco2e_per_tonne_km,
        "epa_aircraft_kgco2e_per_tonne_km": factors.aircraft_kgco2e_per_tonne_km,
        "epa_ch4_gwp": factors.methane_gwp,
        "epa_n2o_gwp": factors.nitrous_oxide_gwp,
        "openap_models": OPENAP_MODELS,
        "openap_distance_grid_miles": DISTANCE_GRID_MILES,
        "smoke_evaluation": smoke,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def write_screening_report(
    path: Path,
    summary: pd.DataFrame,
    smoke: dict[str, object] | None,
    months: list[int],
) -> None:
    focus = summary[
        (summary["deadline_hours"] == 24)
        & (summary["recovery_target"] == 0.95)
    ].copy()
    lines = [
        "# Multimodal recovery experiment screening",
        "",
        f"Scope: 2025 months {', '.join(str(month) for month in months)}.",
        "",
        "## Primary comparison",
        "",
        "The table reports a 95% recovery target within 24 hours. Higher feasible-demand share and higher "
        "air-reference advantage survival are preferred. Lower emissions per recovered short ton are preferred.",
        "",
        "| Regime | Feasible demand share | kg CO2e/recovered short ton | Air-reference advantage survival |",
        "|---|---:|---:|---:|",
    ]
    aggregate = (
        focus.groupby("regime", as_index=False)
        .agg(
            feasible_demand=("feasible_demand_share", "mean"),
            emissions_intensity=("kgco2e_per_recovered_short_ton", "mean"),
            survival=("air_advantage_survival", "mean"),
        )
        .sort_values("regime")
    )
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.regime} | {row.feasible_demand:.3f} | {row.emissions_intensity:.1f} | {row.survival:.3f} |"
        )
    if smoke is not None:
        lines.extend(["", "## Smoke-test decision", "", f"Usable: **{smoke['usable']}**.", ""])
        for name, passed in smoke["checks"].items():
            lines.append(f"- {name}: {passed}")
        lines.extend(
            [
                "",
                "The full-year experiment proceeds only when all smoke checks pass. A failed check requires revising "
                "the empirical design or narrowing the claim before additional computation.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Air-ground freight recovery emissions experiment")
    parser.add_argument("--months", default="1", help="Comma-separated months, ranges, or 'all'")
    parser.add_argument("--refresh-openap", action="store_true")
    parser.add_argument("--label", default="smoke")
    args = parser.parse_args()

    months = parse_months(args.months)
    RESULTS.mkdir(parents=True, exist_ok=True)
    factors = read_epa_factors()
    grid = build_openap_factor_grid(factors, refresh=args.refresh_openap)

    all_details = []
    all_episodes = []
    all_services = []
    all_freighter = []
    for month in months:
        print(f"START 2025-{month:02d}", flush=True)
        service, freighter, episodes, detail = run_month(2025, month, factors, grid)
        service = service.assign(analysis_month=month)
        freighter = freighter.assign(analysis_month=month)
        episodes = episodes.assign(year=2025, month=month)
        all_services.append(service)
        all_freighter.append(freighter)
        all_episodes.append(episodes)
        all_details.append(detail)
        print(
            f"DONE 2025-{month:02d}: {len(episodes):,} episodes, "
            f"{episodes['demand_tons'].sum():,.1f} expected short tons",
            flush=True,
        )

    service_all = pd.concat(all_services, ignore_index=True)
    freighter_all = pd.concat(all_freighter, ignore_index=True)
    episodes_all = pd.concat(all_episodes, ignore_index=True)
    detail_all = pd.concat(all_details, ignore_index=True)
    summary = summarize_frontiers(detail_all)
    smoke = evaluate_smoke(episodes_all, service_all, detail_all, summary, factors) if months == [1] else None

    prefix = RESULTS / args.label
    service_all.to_csv(prefix.with_name(prefix.name + "_service_capacity.csv"), index=False)
    freighter_all.to_csv(prefix.with_name(prefix.name + "_freighter_context.csv"), index=False)
    episodes_all.to_csv(prefix.with_name(prefix.name + "_episodes.csv"), index=False)
    detail_all.to_csv(prefix.with_name(prefix.name + "_frontier_detail.csv"), index=False)
    summary.to_csv(prefix.with_name(prefix.name + "_frontier_summary.csv"), index=False)
    grid.to_csv(prefix.with_name(prefix.name + "_openap_factor_grid.csv"), index=False)
    write_methodology_manifest(prefix.with_name(prefix.name + "_methodology.json"), factors, months, smoke)
    write_screening_report(prefix.with_name(prefix.name + "_screening.md"), summary, smoke, months)

    if smoke is not None:
        print(json.dumps(smoke, indent=2, ensure_ascii=True), flush=True)
        if not smoke["usable"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
