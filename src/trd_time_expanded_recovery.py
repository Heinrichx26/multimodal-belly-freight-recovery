from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
try:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
except ModuleNotFoundError:
    from optimization_backend import Bounds, LinearConstraint, coo_matrix, milp

import trd_multimodal_recovery as base


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "trd_time_expanded_recovery"
AIRPORTS_CSV = DATA / "reference" / "ourairports_airports.csv"

DEADLINES = (12, 24, 48)
RECOVERY_TARGETS = (0.80, 0.95, 1.00)
REGIMES = (
    "same_carrier_air",
    "coordinated_air",
    "same_carrier_multimodal",
    "coordinated_multimodal",
)


@dataclass(frozen=True)
class ExperimentConfig:
    passenger_mass_lb: float = 220.0
    residual_capacity_fraction: float = 0.50
    road_circuity: float = 1.18
    road_speed_mph: float = 55.0
    road_terminal_hours: float = 2.0
    transfer_handling_hours: float = 1.0
    alternate_airport_radius_miles: float = 250.0
    alternate_airports_per_side: int = 4
    flights_per_alternate: int = 3
    allow_cross_month_recovery: bool = False
    pool_shared_ground_movements: bool = False
    ground_dispatch_window_hours: float = 1.0


@dataclass(frozen=True)
class RoadFactors:
    vehicle_kgco2e_per_mile: float
    shared_kgco2e_per_short_ton_mile: float
    implied_average_payload_short_tons: float


def road_factors() -> RoadFactors:
    workbook = load_workbook(base.EPA_WORKBOOK, read_only=True, data_only=True)
    sheet = workbook.active
    methane_gwp = float(sheet.cell(8, 4).value)
    nitrous_oxide_gwp = float(sheet.cell(9, 4).value)
    rows = {}
    for row in sheet.iter_rows(min_row=421, max_row=428, values_only=True):
        if row[2] and isinstance(row[3], (int, float)):
            rows[str(row[2])] = (float(row[3]), float(row[4]), float(row[5]), str(row[6]))
    vehicle = rows["Medium- and Heavy-Duty Truck"]
    shared = rows["Medium- and Heavy-Duty TruckC"]
    vehicle_factor = vehicle[0] + vehicle[1] / 1000 * methane_gwp + vehicle[2] / 1000 * nitrous_oxide_gwp
    shared_factor = shared[0] + shared[1] / 1000 * methane_gwp + shared[2] / 1000 * nitrous_oxide_gwp
    return RoadFactors(
        vehicle_kgco2e_per_mile=vehicle_factor,
        shared_kgco2e_per_short_ton_mile=shared_factor,
        implied_average_payload_short_tons=vehicle_factor / shared_factor,
    )


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_miles = 3958.7613
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_miles * math.asin(min(1.0, math.sqrt(value)))


def load_airports() -> pd.DataFrame:
    columns = ["iata_code", "latitude_deg", "longitude_deg", "iso_country", "iso_region"]
    frame = pd.read_csv(AIRPORTS_CSV, usecols=columns, low_memory=False)
    frame = frame.dropna(subset=["iata_code", "latitude_deg", "longitude_deg"]).copy()
    frame["iata_code"] = frame["iata_code"].astype(str).str.upper()
    frame = frame[frame["iata_code"].str.fullmatch(r"[A-Z0-9]{3}")]
    return frame.drop_duplicates("iata_code").set_index("iata_code")


def road_connected(origin: str, destination: str, airports: pd.DataFrame) -> bool:
    if origin not in airports.index or destination not in airports.index:
        return False
    left = airports.loc[origin]
    right = airports.loc[destination]
    if left.iso_country != right.iso_country or left.iso_country != "US":
        return False
    isolated = {"US-AK", "US-HI", "US-PR", "US-VI", "US-GU", "US-AS", "US-MP"}
    if left.iso_region in isolated or right.iso_region in isolated:
        return left.iso_region == right.iso_region
    return True


def road_distance_miles(
    origin: str,
    destination: str,
    airports: pd.DataFrame,
    circuity: float,
) -> float | None:
    if not road_connected(origin, destination, airports):
        return None
    left = airports.loc[origin]
    right = airports.loc[destination]
    straight = haversine_miles(
        float(left.latitude_deg),
        float(left.longitude_deg),
        float(right.latitude_deg),
        float(right.longitude_deg),
    )
    return straight * circuity


def build_events(current: pd.DataFrame, service: pd.DataFrame) -> pd.DataFrame:
    attached = base.attach_prior_service(current, service)
    events = attached[(attached["Cancelled"] > 0) & (attached["cargo_lb_per_departure"] > 0)].copy()
    events = events[events["scheduled_departure"].notna()].copy()
    events["event_id"] = np.arange(len(events), dtype=int)
    events["demand_short_tons"] = events["cargo_lb_per_departure"] / base.LB_PER_SHORT_TON
    events["air_distance_miles"] = events["distance_miles"].fillna(events["Distance"])
    events["air_distance_km"] = events["air_distance_miles"] * base.MILE_TO_KM
    events["normal_belly_kgco2e_per_short_ton"] = (
        0.90718474
        * events["air_distance_km"]
        * events["marginal_kgco2e_per_tonne_km"]
    )
    return events[
        [
            "event_id",
            "FlightDate",
            "scheduled_departure",
            "UNIQUE_CARRIER",
            "ORIGIN",
            "DEST",
            "demand_short_tons",
            "air_distance_miles",
            "normal_belly_kgco2e_per_short_ton",
            "CancellationCode",
        ]
    ].reset_index(drop=True)


def build_recovery_flights(candidates: pd.DataFrame, service: pd.DataFrame) -> pd.DataFrame:
    flights = base.attach_prior_service(candidates[candidates["operated"]].copy(), service)
    flights = flights[
        (flights["usable_residual_tons"] > 0)
        & flights["scheduled_departure"].notna()
        & flights["scheduled_arrival"].notna()
        & flights["marginal_kgco2e_per_tonne_km"].notna()
    ].copy()
    flights["flight_id"] = np.arange(len(flights), dtype=int)
    flights["flight_distance_miles"] = flights["distance_miles"].fillna(flights["Distance"])
    flights["arr_delay_minutes"] = pd.to_numeric(flights["ArrDelayMinutes"], errors="coerce").fillna(0.0)
    flights["dep_delay_minutes"] = pd.to_numeric(flights["DepDelayMinutes"], errors="coerce").fillna(0.0)
    flights["air_kgco2e_per_short_ton"] = (
        flights["marginal_kgco2e_per_tonne_km"]
        * 0.90718474
        * flights["flight_distance_miles"]
        * base.MILE_TO_KM
    )
    return flights[
        [
            "flight_id",
            "FlightDate",
            "scheduled_departure",
            "scheduled_arrival",
            "arr_delay_minutes",
            "dep_delay_minutes",
            "UNIQUE_CARRIER",
            "ORIGIN",
            "DEST",
            "usable_residual_tons",
            "flight_distance_miles",
            "air_kgco2e_per_short_ton",
        ]
    ].reset_index(drop=True)


def nearby_airports(
    airport: str,
    available: set[str],
    airports: pd.DataFrame,
    config: ExperimentConfig,
) -> list[tuple[str, float]]:
    values = []
    for candidate in available:
        if candidate == airport:
            continue
        distance = road_distance_miles(candidate, airport, airports, config.road_circuity)
        if distance is not None and distance <= config.alternate_airport_radius_miles:
            values.append((candidate, distance))
    return sorted(values, key=lambda item: item[1])[: config.alternate_airports_per_side]


def select_flights(
    frame: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    carrier: str,
    coordinated: bool,
    earliest_departure: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    lower = start if earliest_departure is None else max(start, earliest_departure)
    selected = frame[
        (frame["scheduled_departure"] > lower)
        & (frame["scheduled_arrival"] <= end)
    ]
    if not coordinated:
        selected = selected[selected["UNIQUE_CARRIER"] == carrier]
    return selected


def build_arcs(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    airports: pd.DataFrame,
    deadline_hours: int,
    regime: str,
    config: ExperimentConfig,
    road: RoadFactors,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coordinated = regime.startswith("coordinated")
    multimodal = regime.endswith("multimodal")
    direct_index = {key: group for key, group in flights.groupby(["ORIGIN", "DEST"])}
    origins = set(flights["ORIGIN"].astype(str))
    destinations = set(flights["DEST"].astype(str))
    nearby_cache: dict[tuple[str, str], list[tuple[str, float]]] = {}
    arc_rows: list[dict[str, object]] = []
    activation_rows: list[dict[str, object]] = []
    activation_lookup: dict[str, int] = {}

    def add_activation(key: str, distance: float, max_tons: float, mode: str) -> int:
        if key in activation_lookup:
            activation_id = activation_lookup[key]
            record = activation_rows[activation_id]
            record["compatible_demand_short_tons"] += max_tons
            record["max_vehicles"] = int(
                math.ceil(
                    record["compatible_demand_short_tons"]
                    / road.implied_average_payload_short_tons
                )
            )
            return activation_id

        activation_id = len(activation_rows)
        activation_lookup[key] = activation_id
        activation_rows.append(
            {
                "activation_id": activation_id,
                "activation_key": key,
                "mode": mode,
                "road_distance_miles": distance,
                "payload_per_vehicle_short_tons": road.implied_average_payload_short_tons,
                "compatible_demand_short_tons": max_tons,
                "max_vehicles": int(math.ceil(max_tons / road.implied_average_payload_short_tons)),
                "fixed_kgco2e_per_vehicle": distance * road.vehicle_kgco2e_per_mile,
            }
        )
        return activation_id

    def add_air_arcs(
        event: object,
        selected: pd.DataFrame,
        mode: str,
        activation_id: int | None = None,
        activation_key: str | None = None,
        activation_distance: float | None = None,
        limit: int | None = None,
    ) -> None:
        if selected.empty:
            return
        ranked = selected.sort_values(["air_kgco2e_per_short_ton", "scheduled_arrival"])
        if limit is not None:
            ranked = ranked.head(limit)
        for flight in ranked.itertuples(index=False):
            flight_activation_id = activation_id
            flight_arrival = pd.Timestamp(flight.scheduled_arrival)
            ground_start = flight_arrival
            if activation_key is not None:
                if mode == "destination_air_ground":
                    ground_start = flight_arrival
                else:
                    ground_start = pd.Timestamp(event.scheduled_departure)
                if config.pool_shared_ground_movements:
                    ground_start = ground_start.ceil(
                        f"{config.ground_dispatch_window_hours:g}h"
                    )
                activation_suffix = (
                    ground_start.isoformat()
                    if config.pool_shared_ground_movements
                    else str(int(flight.flight_id))
                )
                flight_activation_id = add_activation(
                    f"{activation_key}:{activation_suffix}",
                    float(activation_distance),
                    float(event.demand_short_tons),
                    mode,
                )
            if mode == "origin_ground_air":
                completion_time = flight_arrival
            elif mode == "destination_air_ground":
                completion_time = ground_start + pd.Timedelta(
                    hours=(
                        config.transfer_handling_hours
                        + float(activation_distance) / config.road_speed_mph
                    )
                )
            else:
                completion_time = flight_arrival
            if completion_time > pd.Timestamp(event.scheduled_departure) + pd.Timedelta(
                hours=deadline_hours
            ):
                continue
            arc_rows.append(
                {
                    "arc_id": len(arc_rows),
                    "event_id": int(event.event_id),
                    "flight_id": int(flight.flight_id),
                    "activation_id": flight_activation_id,
                    "mode": mode,
                    "path_origin": str(flight.ORIGIN),
                    "path_destination": str(flight.DEST),
                    "completion_time": completion_time,
                    "capacity_short_tons": min(
                        float(event.demand_short_tons), float(flight.usable_residual_tons)
                    ),
                    "variable_kgco2e_per_short_ton": float(flight.air_kgco2e_per_short_ton),
                }
            )

    for event in events.itertuples(index=False):
        start = pd.Timestamp(event.scheduled_departure)
        end = start + pd.Timedelta(hours=deadline_hours)
        direct = select_flights(
            direct_index.get((event.ORIGIN, event.DEST)),
            start,
            end,
            str(event.UNIQUE_CARRIER),
            coordinated,
        )
        add_air_arcs(event, direct, "direct_belly")

        if not multimodal:
            continue

        direct_road_distance = road_distance_miles(
            str(event.ORIGIN), str(event.DEST), airports, config.road_circuity
        )
        if direct_road_distance is not None:
            completion_hours = config.road_terminal_hours + direct_road_distance / config.road_speed_mph
            dispatch_time = pd.Timestamp(event.scheduled_departure)
            if config.pool_shared_ground_movements:
                dispatch_time = dispatch_time.ceil(
                    f"{config.ground_dispatch_window_hours:g}h"
                )
            if (
                dispatch_time + pd.Timedelta(hours=completion_hours)
                <= pd.Timestamp(event.scheduled_departure) + pd.Timedelta(hours=deadline_hours)
            ):
                direct_key = (
                    f"direct_road:{event.ORIGIN}:{event.DEST}:{dispatch_time.isoformat()}"
                    if config.pool_shared_ground_movements
                    else f"direct_road:{event.ORIGIN}:{event.DEST}:{pd.Timestamp(event.scheduled_departure).isoformat()}"
                )
                activation_id = add_activation(
                    direct_key,
                    direct_road_distance,
                    float(event.demand_short_tons),
                    "direct_road",
                )
                arc_rows.append(
                    {
                        "arc_id": len(arc_rows),
                        "event_id": int(event.event_id),
                        "flight_id": np.nan,
                        "activation_id": activation_id,
                        "mode": "direct_road",
                        "path_origin": str(event.ORIGIN),
                        "path_destination": str(event.DEST),
                        "completion_time": dispatch_time + pd.Timedelta(hours=completion_hours),
                        "capacity_short_tons": float(event.demand_short_tons),
                        "variable_kgco2e_per_short_ton": 0.0,
                    }
                )

        destination_key = (str(event.DEST), "destination")
        if destination_key not in nearby_cache:
            nearby_cache[destination_key] = nearby_airports(
                str(event.DEST), destinations, airports, config
            )
        for alternate, road_miles in nearby_cache[destination_key]:
            route = direct_index.get((str(event.ORIGIN), alternate))
            if route is None:
                continue
            latest_air_arrival = end - pd.Timedelta(
                hours=config.transfer_handling_hours + road_miles / config.road_speed_mph
            )
            selected = select_flights(
                route,
                start,
                latest_air_arrival,
                str(event.UNIQUE_CARRIER),
                coordinated,
            )
            if selected.empty:
                continue
            add_air_arcs(
                event,
                selected,
                "destination_air_ground",
                activation_key=(
                    f"destination:{alternate}:{event.DEST}"
                    if config.pool_shared_ground_movements
                    else f"destination:{alternate}:{event.DEST}:{event.ORIGIN}"
                ),
                activation_distance=road_miles,
                limit=config.flights_per_alternate,
            )

        origin_key = (str(event.ORIGIN), "origin")
        if origin_key not in nearby_cache:
            nearby_cache[origin_key] = nearby_airports(
                str(event.ORIGIN), origins, airports, config
            )
        for alternate, road_miles in nearby_cache[origin_key]:
            route = direct_index.get((alternate, str(event.DEST)))
            if route is None:
                continue
            earliest = start + pd.Timedelta(
                hours=config.transfer_handling_hours + road_miles / config.road_speed_mph
            )
            if config.pool_shared_ground_movements:
                pooled_dispatch = start.ceil(
                    f"{config.ground_dispatch_window_hours:g}h"
                )
                earliest = pooled_dispatch + pd.Timedelta(
                    hours=config.transfer_handling_hours + road_miles / config.road_speed_mph
                )
            selected = select_flights(
                route,
                start,
                end,
                str(event.UNIQUE_CARRIER),
                coordinated,
                earliest_departure=earliest,
            )
            if selected.empty:
                continue
            add_air_arcs(
                event,
                selected,
                "origin_ground_air",
                activation_key=(
                    f"origin:{event.ORIGIN}:{alternate}"
                    if config.pool_shared_ground_movements
                    else f"origin:{alternate}:{event.DEST}:{event.ORIGIN}"
                ),
                activation_distance=road_miles,
                limit=config.flights_per_alternate,
            )

    arcs = pd.DataFrame(arc_rows)
    activations = pd.DataFrame(activation_rows)
    return arcs, activations


def optimization_problem(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    recovery_floor: float | None,
    maximize_recovery: bool,
    integer_vehicles: bool = False,
) -> tuple[np.ndarray, np.ndarray, Bounds, LinearConstraint]:
    n_x = len(arcs)
    n_y = len(activations)
    n_vars = n_x + n_y
    c = np.zeros(n_vars)
    if maximize_recovery:
        c[:n_x] = -1.0
        if n_y:
            c[n_x:] = 0.0
    else:
        c[:n_x] = arcs["variable_kgco2e_per_short_ton"].to_numpy(dtype=float)
        if n_y:
            c[n_x:] = activations["fixed_kgco2e_per_vehicle"].to_numpy(dtype=float)

    lower = np.zeros(n_vars)
    upper = np.empty(n_vars)
    upper[:n_x] = arcs["capacity_short_tons"].to_numpy(dtype=float)
    if n_y:
        upper[n_x:] = activations["max_vehicles"].to_numpy(dtype=float)
    bounds = Bounds(lower, upper)
    integrality = np.zeros(n_vars, dtype=int)
    if integer_vehicles and n_y:
        integrality[n_x:] = 1

    row_indices: list[int] = []
    column_indices: list[int] = []
    values: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    def add_row(entries: list[tuple[int, float]], row_lb: float, row_ub: float) -> None:
        row = len(lb)
        for column, value in entries:
            row_indices.append(row)
            column_indices.append(column)
            values.append(value)
        lb.append(row_lb)
        ub.append(row_ub)

    event_demand = events.set_index("event_id")["demand_short_tons"].to_dict()
    for event_id, group in arcs.groupby("event_id"):
        add_row(
            [(int(arc_id), 1.0) for arc_id in group["arc_id"]],
            0.0,
            float(event_demand[int(event_id)]),
        )

    flight_capacity = flights.set_index("flight_id")["usable_residual_tons"].to_dict()
    flight_arcs = arcs.dropna(subset=["flight_id"])
    for flight_id, group in flight_arcs.groupby("flight_id"):
        add_row(
            [(int(arc_id), 1.0) for arc_id in group["arc_id"]],
            0.0,
            float(flight_capacity[int(flight_id)]),
        )

    if n_y:
        payload = activations.set_index("activation_id")["payload_per_vehicle_short_tons"].to_dict()
        for activation_id, group in arcs.dropna(subset=["activation_id"]).groupby("activation_id"):
            entries = [(int(arc_id), 1.0) for arc_id in group["arc_id"]]
            entries.append((n_x + int(activation_id), -float(payload[int(activation_id)])))
            add_row(entries, -np.inf, 0.0)

    if recovery_floor is not None:
        add_row([(int(arc_id), 1.0) for arc_id in arcs["arc_id"]], recovery_floor, np.inf)

    matrix = coo_matrix((values, (row_indices, column_indices)), shape=(len(lb), n_vars)).tocsr()
    return c, integrality, bounds, LinearConstraint(matrix, np.asarray(lb), np.asarray(ub))


def solve(
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    recovery_floor: float | None,
    maximize_recovery: bool,
    integer_vehicles: bool = False,
    time_limit_seconds: float = 180.0,
    mip_relative_gap: float = 1e-7,
) -> object:
    if arcs.empty:
        return None
    c, integrality, bounds, constraints = optimization_problem(
        events,
        flights,
        arcs,
        activations,
        recovery_floor,
        maximize_recovery,
        integer_vehicles,
    )
    return milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "time_limit": time_limit_seconds,
            "mip_rel_gap": mip_relative_gap,
            "presolve": True,
        },
    )


def summarize_solution(
    result: object,
    events: pd.DataFrame,
    flights: pd.DataFrame,
    arcs: pd.DataFrame,
    activations: pd.DataFrame,
    air_factor: float,
    deadline: int,
    target: float,
    regime: str,
    maximum_recovery: float,
    target_feasible: bool,
    integer_vehicles: bool = False,
) -> tuple[dict[str, object], pd.DataFrame]:
    n_x = len(arcs)
    x = np.zeros(n_x) if result is None or result.x is None else np.maximum(result.x[:n_x], 0.0)
    y_relaxed = (
        np.zeros(len(activations))
        if result is None or result.x is None or activations.empty
        else np.maximum(result.x[n_x:], 0.0)
    )
    y = np.rint(y_relaxed) if integer_vehicles else y_relaxed
    allocations = arcs.copy()
    allocations["allocated_short_tons"] = x
    allocations = allocations[allocations["allocated_short_tons"] > 1e-8].copy()
    if allocations.empty:
        recovered_by_event = pd.Series(dtype=float)
    else:
        recovered_by_event = allocations.groupby("event_id")["allocated_short_tons"].sum()
    event_metrics = events.set_index("event_id").copy()
    event_metrics["recovered_short_tons"] = recovered_by_event.reindex(event_metrics.index).fillna(0.0)
    event_metrics["recovery_fraction"] = (
        event_metrics["recovered_short_tons"] / event_metrics["demand_short_tons"]
    ).clip(upper=1.0)

    variable_emissions = float(
        np.dot(x, arcs["variable_kgco2e_per_short_ton"].to_numpy(dtype=float))
    )
    flight_distance = flights.set_index("flight_id")["flight_distance_miles"].to_dict()
    attributional_air_coefficients = np.zeros(n_x, dtype=float)
    for row in arcs.dropna(subset=["flight_id"]).itertuples(index=False):
        attributional_air_coefficients[int(row.arc_id)] = (
            air_factor
            * 0.90718474
            * base.MILE_TO_KM
            * float(flight_distance[int(row.flight_id)])
        )
    relaxed_fixed_emissions = (
        np.nan
        if integer_vehicles
        else (
            float(np.dot(y_relaxed, activations["fixed_kgco2e_per_vehicle"].to_numpy(dtype=float)))
            if len(activations)
            else 0.0
        )
    )
    fixed_emissions = (
        float(np.dot(y, activations["fixed_kgco2e_per_vehicle"].to_numpy(dtype=float)))
        if len(activations)
        else 0.0
    )
    recovered = float(x.sum())
    demand = float(events["demand_short_tons"].sum())
    normal_belly = float(
        (
            event_metrics["recovered_short_tons"]
            * event_metrics["normal_belly_kgco2e_per_short_ton"]
        ).sum()
    )
    air_reference_per_ton = (
        events.set_index("event_id")["air_distance_miles"]
        * base.MILE_TO_KM
        * 0.90718474
        * air_factor
    )
    air_reference = float(
        (event_metrics["recovered_short_tons"] * air_reference_per_ton).sum()
    )
    emissions = variable_emissions + fixed_emissions
    attributional_emissions = float(
        np.dot(x, attributional_air_coefficients) + fixed_emissions
    )
    relaxed_emissions = (
        np.nan if integer_vehicles else variable_emissions + relaxed_fixed_emissions
    )
    normal_advantage = air_reference - normal_belly
    recovered_advantage = air_reference - emissions

    mode_tons = allocations.groupby("mode")["allocated_short_tons"].sum().to_dict()
    activation_counts = {}
    if len(activations):
        used = activations.copy()
        used["vehicles"] = y
        activation_counts = used.groupby("mode")["vehicles"].sum().to_dict()
    summary = {
        "deadline_hours": deadline,
        "recovery_target": target,
        "regime": regime,
        "solver_status": None if result is None else int(result.status),
        "solver_success": bool(result is not None and result.success),
        "solver_mip_gap": (
            np.nan
            if result is None or getattr(result, "mip_gap", None) is None
            else float(result.mip_gap)
        ),
        "solver_mip_nodes": (
            np.nan
            if result is None or getattr(result, "mip_node_count", None) is None
            else float(result.mip_node_count)
        ),
        "events": len(events),
        "demand_short_tons": demand,
        "maximum_recoverable_short_tons": maximum_recovery,
        "maximum_recovery_rate": maximum_recovery / demand if demand else np.nan,
        "target_feasible": target_feasible,
        "recovered_short_tons": recovered,
        "recovery_rate": recovered / demand if demand else np.nan,
        "events_recovered_at_least_80pct": float((event_metrics["recovery_fraction"] >= 0.80).mean()),
        "events_recovered_at_least_95pct": float((event_metrics["recovery_fraction"] >= 0.95).mean()),
        "variable_kgco2e": variable_emissions,
        "relaxed_fixed_road_kgco2e": relaxed_fixed_emissions,
        "relaxed_recovery_kgco2e_lower_bound": relaxed_emissions,
        "relaxed_kgco2e_per_recovered_short_ton": relaxed_emissions / recovered if recovered else np.nan,
        "fixed_road_kgco2e": fixed_emissions,
        "recovery_kgco2e": emissions,
        "kgco2e_per_recovered_short_ton": emissions / recovered if recovered else np.nan,
        "attributional_kgco2e": attributional_emissions,
        "attributional_kgco2e_per_recovered_short_ton": (
            attributional_emissions / recovered if recovered else np.nan
        ),
        "normal_belly_kgco2e": normal_belly,
        "excess_over_normal_belly_kgco2e": emissions - normal_belly,
        "excess_over_normal_belly_pct": emissions / normal_belly - 1 if normal_belly else np.nan,
        "attributional_excess_over_reference_pct": (
            attributional_emissions / air_reference - 1 if air_reference else np.nan
        ),
        "air_reference_kgco2e": air_reference,
        "air_advantage_survival": recovered_advantage / normal_advantage if normal_advantage > 0 else np.nan,
        "direct_belly_short_tons": float(mode_tons.get("direct_belly", 0.0)),
        "direct_road_short_tons": float(mode_tons.get("direct_road", 0.0)),
        "destination_air_ground_short_tons": float(mode_tons.get("destination_air_ground", 0.0)),
        "origin_ground_air_short_tons": float(mode_tons.get("origin_ground_air", 0.0)),
        "direct_road_vehicles": float(activation_counts.get("direct_road", 0.0)),
        "destination_transfer_vehicles": float(activation_counts.get("destination_air_ground", 0.0)),
        "origin_transfer_vehicles": float(activation_counts.get("origin_ground_air", 0.0)),
    }
    event_metrics = event_metrics.reset_index()
    event_metrics["deadline_hours"] = deadline
    event_metrics["recovery_target"] = target
    event_metrics["regime"] = regime
    return summary, event_metrics


def run_month(
    year: int,
    month: int,
    factors: base.EmissionFactors,
    road: RoadFactors,
    grid: pd.DataFrame,
    airports: pd.DataFrame,
    config: ExperimentConfig,
    save_focus_details: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source_year, source_month = base.prior_period(year, month)
    service, _ = base.read_t100_service(
        source_year,
        source_month,
        grid,
        passenger_mass_lb=config.passenger_mass_lb,
        capacity_availability=config.residual_capacity_fraction,
    )
    current, candidates = base.load_schedule_window(
        year,
        month,
        include_following=config.allow_cross_month_recovery,
    )
    events = build_events(current, service)
    flights = build_recovery_flights(candidates, service)
    summary_rows = []
    focus_rows = []

    for deadline in DEADLINES:
        for regime in REGIMES:
            print(f"  BUILD {deadline:02d}h {regime}", flush=True)
            integer_vehicles = regime.endswith("multimodal")
            arcs, activations = build_arcs(
                events, flights, airports, deadline, regime, config, road
            )
            maximum_result = solve(
                events,
                flights,
                arcs,
                activations,
                recovery_floor=None,
                maximize_recovery=True,
                integer_vehicles=integer_vehicles,
            )
            maximum_recovery = (
                0.0
                if maximum_result is None or maximum_result.x is None
                else float(np.maximum(maximum_result.x[: len(arcs)], 0.0).sum())
            )
            maximum_clean_result = (
                solve(
                    events,
                    flights,
                    arcs,
                    activations,
                    recovery_floor=max(0.0, maximum_recovery - 1e-6),
                    maximize_recovery=False,
                    integer_vehicles=integer_vehicles,
                )
                if maximum_recovery > 1e-8
                else maximum_result
            )
            demand = float(events["demand_short_tons"].sum())
            for target in RECOVERY_TARGETS:
                floor = target * demand
                feasible = maximum_recovery >= floor - 1e-7
                result = (
                    solve(
                        events,
                        flights,
                        arcs,
                        activations,
                        recovery_floor=floor,
                        maximize_recovery=False,
                        integer_vehicles=integer_vehicles,
                    )
                    if feasible
                    else maximum_clean_result
                )
                summary, event_metrics = summarize_solution(
                    result,
                    events,
                    flights,
                    arcs,
                    activations,
                    factors.aircraft_kgco2e_per_tonne_km,
                    deadline,
                    target,
                    regime,
                    maximum_recovery,
                    feasible,
                    integer_vehicles=integer_vehicles,
                )
                summary.update({"year": year, "month": month})
                summary_rows.append(summary)
                if save_focus_details and deadline == 24 and target == 0.95:
                    event_metrics["year"] = year
                    event_metrics["month"] = month
                    focus_rows.append(event_metrics)
                print(
                    f"    TARGET {target:.2f}: max={maximum_recovery / demand:.3f}, "
                    f"actual={summary['recovery_rate']:.3f}, kg/t={summary['kgco2e_per_recovered_short_ton']:.1f}",
                    flush=True,
                )
    return service, events, pd.DataFrame(summary_rows), pd.concat(focus_rows, ignore_index=True)


def smoke_evaluation(summary: pd.DataFrame, events: pd.DataFrame, service: pd.DataFrame) -> dict[str, object]:
    focus_24 = summary[
        (summary["deadline_hours"] == 24) & (summary["recovery_target"] == 0.80)
    ].set_index("regime")
    focus_48 = summary[
        (summary["deadline_hours"] == 48) & (summary["recovery_target"] == 0.95)
    ].set_index("regime")
    coordinated_air = focus_24.loc["coordinated_air"]
    coordinated_multimodal = focus_24.loc["coordinated_multimodal"]
    same_air = focus_24.loc["same_carrier_air"]
    coordinated_air_48 = focus_48.loc["coordinated_air"]
    checks = {
        "at_least_500_cancellation_events": bool(len(events) >= 500),
        "payload_coverage_at_least_95pct": bool(float((service["payload_lb_per_departure"] > 0).mean()) >= 0.95),
        "coordinated_multimodal_reaches_80pct_within_24h": bool(coordinated_multimodal.target_feasible),
        "coordinated_air_reaches_95pct_within_48h": bool(coordinated_air_48.target_feasible),
        "coordination_improves_maximum_recovery_by_1pp": bool(coordinated_air.maximum_recovery_rate >= same_air.maximum_recovery_rate + 0.01),
        "multimodality_improves_maximum_recovery_by_5pp": bool(coordinated_multimodal.maximum_recovery_rate >= coordinated_air.maximum_recovery_rate + 0.05),
        "recovery_changes_emissions_by_2pct": bool(abs(coordinated_multimodal.excess_over_normal_belly_pct) >= 0.02),
        "solver_completed_primary_scenario": bool(coordinated_multimodal.solver_success),
    }
    return {
        "usable": all(checks.values()),
        "checks": checks,
        "events": len(events),
        "expected_displaced_short_tons": float(events["demand_short_tons"].sum()),
        "focus_24h_80pct": focus_24.reset_index().to_dict(orient="records"),
        "focus_48h_95pct": focus_48.reset_index().to_dict(orient="records"),
    }


def add_air_incumbent_bounds(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    frame["implementable_upper_bound_kgco2e"] = frame["recovery_kgco2e"]
    frame["implementable_upper_bound_kgco2e_per_short_ton"] = frame[
        "kgco2e_per_recovered_short_ton"
    ]
    frame["implementable_upper_bound_source"] = np.where(
        frame["regime"].str.endswith("_air"), "air_solution", "multimodal_solution"
    )
    frame["implementable_upper_bound_air_advantage_survival"] = frame["air_advantage_survival"]
    return frame


def write_report(path: Path, summary: pd.DataFrame, smoke: dict[str, object] | None, months: list[int]) -> None:
    focus = summary[
        ((summary["deadline_hours"] == 24) & (summary["recovery_target"] == 0.80))
        | ((summary["deadline_hours"] == 48) & (summary["recovery_target"] == 0.95))
    ]
    aggregate = (
        focus.groupby(["deadline_hours", "recovery_target", "regime"], as_index=False)
        .agg(
            maximum_recovery_rate=("maximum_recovery_rate", "mean"),
            recovery_rate=("recovery_rate", "mean"),
            lower_bound=("relaxed_kgco2e_per_recovered_short_ton", "mean"),
            upper_bound=("implementable_upper_bound_kgco2e_per_short_ton", "mean"),
            survival=("implementable_upper_bound_air_advantage_survival", "mean"),
        )
        .sort_values("regime")
    )
    lines = [
        "# Time-expanded multimodal recovery experiment",
        "",
        f"Scope: 2025 months {', '.join(str(value) for value in months)}.",
        "",
        "The comparison covers an 80% recovery target within 24 hours and a 95% target within 48 hours. "
        "Higher recovery and advantage survival are preferred. Lower emissions bounds are preferred.",
        "",
        "| Deadline | Target | Regime | Maximum recovery | Optimized recovery | Emissions lower bound | Implementable upper bound | Air advantage survival |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.deadline_hours:.0f} h | {row.recovery_target:.0%} | {row.regime} | "
            f"{row.maximum_recovery_rate:.3f} | {row.recovery_rate:.3f} | "
            f"{row.lower_bound:.1f} | {row.upper_bound:.1f} | {row.survival:.3f} |"
        )
    if smoke is not None:
        lines.extend(["", "## Smoke-test decision", "", f"Usable: **{smoke['usable']}**.", ""])
        for key, value in smoke["checks"].items():
            lines.append(f"- {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-capacity air-ground freight recovery experiment")
    parser.add_argument("--months", default="1")
    parser.add_argument("--label", default="smoke_v2")
    parser.add_argument("--passenger-mass-lb", type=float, default=220.0)
    parser.add_argument("--capacity-fraction", type=float, default=0.50)
    parser.add_argument("--road-circuity", type=float, default=1.18)
    parser.add_argument("--alternate-radius-miles", type=float, default=250.0)
    args = parser.parse_args()

    months = base.parse_months(args.months)
    config = ExperimentConfig(
        passenger_mass_lb=args.passenger_mass_lb,
        residual_capacity_fraction=args.capacity_fraction,
        road_circuity=args.road_circuity,
        alternate_airport_radius_miles=args.alternate_radius_miles,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    factors = base.read_epa_factors()
    road = road_factors()
    grid = base.build_openap_factor_grid(factors)
    airports = load_airports()

    services = []
    events_all = []
    summaries = []
    focus_details = []
    for month in months:
        print(f"START 2025-{month:02d}", flush=True)
        service, events, summary, focus = run_month(
            2025,
            month,
            factors,
            road,
            grid,
            airports,
            config,
            save_focus_details=True,
        )
        service["analysis_month"] = month
        events["year"] = 2025
        events["month"] = month
        services.append(service)
        events_all.append(events)
        summaries.append(summary)
        focus_details.append(focus)

    service_frame = pd.concat(services, ignore_index=True)
    event_frame = pd.concat(events_all, ignore_index=True)
    summary_frame = pd.concat(summaries, ignore_index=True)
    summary_frame = add_air_incumbent_bounds(summary_frame)
    focus_frame = pd.concat(focus_details, ignore_index=True)
    smoke = smoke_evaluation(summary_frame, event_frame, service_frame) if months == [1] else None

    prefix = RESULTS / args.label
    event_frame.to_csv(prefix.with_name(prefix.name + "_events.csv"), index=False)
    summary_frame.to_csv(prefix.with_name(prefix.name + "_scenario_summary.csv"), index=False)
    focus_frame.to_csv(prefix.with_name(prefix.name + "_focus_event_results.csv"), index=False)
    methodology = {
        "analysis_year": 2025,
        "months": months,
        "configuration": asdict(config),
        "road_factors": asdict(road),
        "aircraft_shared_kgco2e_per_tonne_km": factors.aircraft_kgco2e_per_tonne_km,
        "deadlines_hours": DEADLINES,
        "recovery_targets": RECOVERY_TARGETS,
        "regimes": REGIMES,
        "capacity_rule": "Each operated passenger flight has one shared residual-capacity constraint across all cancellation events in its analysis month.",
        "cross_month_recovery": config.allow_cross_month_recovery,
        "delivery_rule": "A path qualifies only when scheduled arrival plus any road transfer falls within the deadline.",
        "road_emissions_rule": "Dedicated emergency movements use the EPA vehicle-mile factor and integer vehicle activations.",
        "smoke_evaluation": smoke,
    }
    prefix.with_name(prefix.name + "_methodology.json").write_text(
        json.dumps(methodology, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    write_report(prefix.with_name(prefix.name + "_screening.md"), summary_frame, smoke, months)

    if smoke is not None:
        print(json.dumps(smoke, indent=2, ensure_ascii=True), flush=True)
        if not smoke["usable"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
