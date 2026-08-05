from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path as FilePath

import numpy as np
import pandas as pd

from .emissions import (
    ROAD_CIRCUITY,
    air_cost_per_short_ton,
    cost_metadata,
    road_cost_per_short_ton,
)
from .paths import enumerate_time_feasible_paths
from .types import Demand, NetworkInstance, Resource, TimeArc, TimeNode


ROOT = FilePath(__file__).resolve().parents[2]
DATA = ROOT / "data"
LB_PER_SHORT_TON = 2000.0
PASSENGER_MASS_LB = 220.0
CAPACITY_AVAILABILITY = 0.50
ROAD_SPEED_MPH = 55.0
ROAD_TERMINAL_HOURS = 2.0


@dataclass(frozen=True)
class AirEpisodeMetadata:
    year: int
    month: int
    flight_date: str
    origin: str
    destination: str
    disrupted_carrier: str
    cancelled_flights: int
    demand_short_tons: float
    candidate_flights: int
    cost_basis: str
    air_cost_source: str
    ground_cost_source: str


def _read_zip_csv(path: FilePath, columns: list[str], member: str | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        target = member or next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(target) as handle:
            return pd.read_csv(handle, usecols=columns, low_memory=False)


def _read_t100_service(year: int, month: int) -> pd.DataFrame:
    path = DATA / "bts_t100_domestic_segment" / f"t100_domestic_segment_all_carriers_{year}_{month:02d}.zip"
    columns = [
        "UNIQUE_CARRIER", "ORIGIN", "DEST", "DEPARTURES_PERFORMED", "PAYLOAD",
        "SEATS", "PASSENGERS", "FREIGHT", "MAIL", "DISTANCE", "AIRCRAFT_CONFIG",
    ]
    frame = _read_zip_csv(path, columns, "T_T100D_SEGMENT_ALL_CARRIER.csv")
    for column in columns[3:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame = frame[
        (frame["DEPARTURES_PERFORMED"] > 0)
        & ((frame["SEATS"] > 0) | (frame["PASSENGERS"] > 0) | (frame["AIRCRAFT_CONFIG"] == 1))
    ].copy()
    grouped = (
        frame.groupby(["UNIQUE_CARRIER", "ORIGIN", "DEST"], as_index=False)
        .agg(
            departures=("DEPARTURES_PERFORMED", "sum"),
            payload_lb=("PAYLOAD", "sum"),
            passengers=("PASSENGERS", "sum"),
            freight_lb=("FREIGHT", "sum"),
            mail_lb=("MAIL", "sum"),
            distance_miles=("DISTANCE", "mean"),
        )
    )
    denominator = grouped["departures"].replace(0, np.nan)
    grouped["cargo_lb_per_departure"] = (
        (grouped["freight_lb"] + grouped["mail_lb"]) / denominator
    ).fillna(0.0)
    grouped["residual_payload_lb"] = (
        grouped["payload_lb"] / denominator
        - PASSENGER_MASS_LB * grouped["passengers"] / denominator
        - grouped["cargo_lb_per_departure"]
    ).clip(lower=0.0)
    grouped["usable_residual_tons"] = (
        grouped["residual_payload_lb"] * CAPACITY_AVAILABILITY / LB_PER_SHORT_TON
    ).clip(lower=0.0)
    return grouped


def _read_schedule(year: int, month: int) -> pd.DataFrame:
    path = DATA / "bts_on_time" / f"bts_on_time_{year}_{month:02d}.zip"
    columns = [
        "FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime",
        "CRSElapsedTime", "Cancelled", "Diverted", "Distance",
    ]
    frame = _read_zip_csv(path, columns)
    frame = frame.rename(
        columns={"Reporting_Airline": "UNIQUE_CARRIER", "Origin": "ORIGIN", "Dest": "DEST"}
    )
    numeric = ["CRSDepTime", "CRSElapsedTime", "Cancelled", "Diverted", "Distance"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["FlightDate"] = pd.to_datetime(frame["FlightDate"], errors="coerce")
    raw_time = frame["CRSDepTime"].astype(int)
    hours = raw_time // 100
    minutes = raw_time % 100
    day_offset = (hours >= 24).astype(int)
    frame["scheduled_departure"] = (
        frame["FlightDate"]
        + pd.to_timedelta(day_offset, unit="D")
        + pd.to_timedelta(hours % 24, unit="h")
        + pd.to_timedelta(minutes, unit="m")
    )
    frame["scheduled_arrival"] = frame["scheduled_departure"] + pd.to_timedelta(
        frame["CRSElapsedTime"].clip(lower=0), unit="m"
    )
    frame["operated"] = (frame["Cancelled"] <= 0) & (frame["Diverted"] <= 0)
    return frame


def _ceil_hours(value: pd.Timedelta) -> int:
    return max(0, int(math.ceil(value.total_seconds() / 3600.0 - 1e-10)))


def build_air_episode(
    year: int = 2025,
    month: int = 1,
    *,
    deadline_hours: int = 24,
    maximum_demands: int = 4,
    maximum_candidate_flights: int = 18,
) -> tuple[NetworkInstance, AirEpisodeMetadata]:
    """Build one data-backed daily cancellation episode."""

    service = _read_t100_service(year, month)
    schedule = _read_schedule(year, month)
    attached = schedule.merge(
        service[[
            "UNIQUE_CARRIER", "ORIGIN", "DEST", "cargo_lb_per_departure",
            "usable_residual_tons", "distance_miles",
        ]],
        on=["UNIQUE_CARRIER", "ORIGIN", "DEST"],
        how="left",
    )
    attached["cargo_lb_per_departure"] = attached["cargo_lb_per_departure"].fillna(0.0)
    attached["demand_short_tons"] = attached["cargo_lb_per_departure"] / LB_PER_SHORT_TON
    cancelled = attached[
        (attached["Cancelled"] > 0)
        & (attached["demand_short_tons"] > 0)
        & attached["scheduled_departure"].notna()
    ].copy()
    if cancelled.empty:
        raise RuntimeError("No cargo-bearing cancellation events were found")
    grouped = (
        cancelled.groupby(["FlightDate", "ORIGIN", "DEST", "UNIQUE_CARRIER"], as_index=False)
        .agg(
            cancelled_flights=("Cancelled", "size"),
            demand_short_tons=("demand_short_tons", "sum"),
            episode_time=("scheduled_departure", "min"),
        )
        .sort_values(["cancelled_flights", "demand_short_tons"], ascending=False)
    )

    selected = None
    candidate_frame = None
    for row in grouped.itertuples(index=False):
        start = pd.Timestamp(row.episode_time)
        end = start + pd.Timedelta(hours=deadline_hours)
        candidates = attached[
            (attached["operated"])
            & (attached["ORIGIN"] == row.ORIGIN)
            & (attached["DEST"] == row.DEST)
            & (attached["scheduled_departure"] > start)
            & (attached["scheduled_arrival"] <= end)
            & (attached["usable_residual_tons"] > 0)
        ].sort_values("scheduled_departure")
        if len(candidates) >= 2:
            selected = row
            candidate_frame = candidates.head(maximum_candidate_flights).copy()
            break
    if selected is None or candidate_frame is None:
        raise RuntimeError("Could not find a cancellation episode with two later usable flights")

    event_rows = cancelled[
        (cancelled["FlightDate"] == selected.FlightDate)
        & (cancelled["ORIGIN"] == selected.ORIGIN)
        & (cancelled["DEST"] == selected.DEST)
        & (cancelled["UNIQUE_CARRIER"] == selected.UNIQUE_CARRIER)
    ].sort_values("scheduled_departure").head(maximum_demands)
    if event_rows.empty:
        raise RuntimeError("Selected episode has no event-level demands")
    start = pd.Timestamp(selected.episode_time)
    locations = (str(selected.ORIGIN), str(selected.DEST))
    nodes = tuple(
        TimeNode(location, time)
        for location in locations
        for time in range(deadline_hours + 1)
    )
    arcs: list[TimeArc] = []
    for location in locations:
        for time in range(deadline_hours):
            arcs.append(
                TimeArc(
                    arc_id=f"wait:{location}:{time}",
                    from_node=TimeNode(location, time),
                    to_node=TimeNode(location, time + 1),
                    mode="wait",
                    cost_per_unit=0.0,
                )
            )
    resources: dict[str, Resource] = {}
    distance_by_row = candidate_frame["Distance"].replace(0.0, np.nan).fillna(
        float(event_rows["Distance"].median()) if "Distance" in event_rows else 500.0
    )
    for index, flight in enumerate(candidate_frame.itertuples(index=False)):
        departure = _ceil_hours(pd.Timestamp(flight.scheduled_departure) - start)
        arrival = _ceil_hours(pd.Timestamp(flight.scheduled_arrival) - start)
        if arrival > deadline_hours or departure >= arrival:
            continue
        resource_id = f"flight:{index}"
        capacity = max(float(flight.usable_residual_tons), 0.05)
        resources[resource_id] = Resource(
            resource_id=resource_id,
            nominal_capacity=capacity,
            fixed_cost_per_unit=0.0,
            reservation_cost_per_unit=0.0,
            capacity_deviation=0.15 * capacity,
            protectable=True,
            resource_type="belly_flight",
        )
        distance_miles = float(flight.Distance) if float(flight.Distance) > 0 else float(distance_by_row.iloc[index])
        cost = air_cost_per_short_ton(distance_miles)
        arcs.append(
            TimeArc(
                arc_id=f"air:{index}",
                from_node=TimeNode(str(selected.ORIGIN), departure),
                to_node=TimeNode(str(selected.DEST), arrival),
                mode="air",
                cost_per_unit=cost,
                resource_usage={resource_id: 1.0},
            )
        )

    demand_total = float(event_rows["demand_short_tons"].sum())
    road_distance = float(event_rows["Distance"].replace(0.0, np.nan).median())
    if not np.isfinite(road_distance):
        road_distance = float(candidate_frame["Distance"].replace(0.0, np.nan).median())
    road_hours = ROAD_TERMINAL_HOURS + ROAD_CIRCUITY * road_distance / ROAD_SPEED_MPH
    road_arrival = int(math.ceil(road_hours))
    if road_arrival <= deadline_hours and np.isfinite(road_distance):
        road_resource = "road:episode"
        resources[road_resource] = Resource(
            resource_id=road_resource,
            nominal_capacity=max(1.2 * demand_total, 0.5),
            fixed_cost_per_unit=0.0,
            reservation_cost_per_unit=0.0,
            capacity_deviation=max(0.08 * demand_total, 0.05),
            protectable=True,
            resource_type="ground_connection",
        )
        road_cost = road_cost_per_short_ton(road_distance)
        arcs.append(
            TimeArc(
                arc_id="road:episode",
                from_node=TimeNode(str(selected.ORIGIN), 0),
                to_node=TimeNode(str(selected.DEST), road_arrival),
                mode="road",
                cost_per_unit=road_cost,
                resource_usage={road_resource: 1.0},
            )
        )

    demands = tuple(
        Demand(
            demand_id=f"cancel:{index}",
            origin=str(selected.ORIGIN),
            destination=str(selected.DEST),
            release_time=0,
            deadline=deadline_hours,
            nominal_quantity=float(row.demand_short_tons),
            demand_deviation=0.15 * float(row.demand_short_tons),
        )
        for index, row in enumerate(event_rows.itertuples(index=False))
    )
    paths = enumerate_time_feasible_paths(
        nodes=nodes,
        arcs=tuple(arcs),
        demands=demands,
        max_paths_per_demand=120,
    )
    if not paths:
        raise RuntimeError("Selected aviation episode has no time-feasible recovery path")
    instance = NetworkInstance(
        nodes=nodes,
        arcs=tuple(arcs),
        demands=demands,
        resources=tuple(resources.values()),
        paths=paths,
        name=f"air_{year}_{month:02d}_{selected.FlightDate:%Y%m%d}_{selected.ORIGIN}_{selected.DEST}",
    )
    metadata = AirEpisodeMetadata(
        year=year,
        month=month,
        flight_date=str(pd.Timestamp(selected.FlightDate).date()),
        origin=str(selected.ORIGIN),
        destination=str(selected.DEST),
        disrupted_carrier=str(selected.UNIQUE_CARRIER),
        cancelled_flights=int(selected.cancelled_flights),
        demand_short_tons=float(event_rows["demand_short_tons"].sum()),
        candidate_flights=len(candidate_frame),
        cost_basis=cost_metadata()["unit"],
        air_cost_source=cost_metadata()["air_source"],
        ground_cost_source=cost_metadata()["ground_source"],
    )
    return instance, metadata
