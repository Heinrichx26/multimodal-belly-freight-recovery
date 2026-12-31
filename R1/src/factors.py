"""Rebuild the optional OpenAP grid and compare with the supplied emission factors."""
from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
from openap import FlightGenerator, FuelFlow, prop
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]
MILE_TO_KM=1.609344
JET_FUEL_CO2_KG_PER_KG=3.16
MODELS=('e170','e190','a319','a320','a321','b752','b763')
MILES=(100,200,300,500,750,1000,1500,2000,2500,3000)


def inventory(path):
    book=load_workbook(path,read_only=True,data_only=True)
    sheet=book.active
    methane=sheet.cell(8,4).value
    nitrous=sheet.cell(9,4).value
    values={}
    for row in sheet.iter_rows(min_row=422,max_row=428,values_only=True):
        values[row[2]]=row[3]+(row[4]*methane+row[5]*nitrous)/1000
    carbon=sheet.cell(428,4).value
    book.close()
    np.testing.assert_allclose(values['Medium- and Heavy-Duty Truck'],1.308286)
    np.testing.assert_allclose(values['Medium- and Heavy-Duty TruckC'],.1874758)
    return values['Aircraft']/carbon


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


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('workbook',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    ratio=inventory(args.workbook)
    models=MODELS[:1] if args.pilot else MODELS
    distances=MILES[:1] if args.pilot else MILES
    rows=[openap_marginal_factor(model,distance,ratio) for model in models for distance in distances]
    frame=pd.DataFrame(rows)
    destination=ROOT/'results'/'factors'
    destination.mkdir(parents=True,exist_ok=True)
    frame.to_csv(destination/('pilot.csv' if args.pilot else 'openap_marginal_factors.csv'),index=False)
    expected=pd.read_csv(ROOT/'data/emissions/openap_marginal_factors.csv').head(len(rows))
    pd.testing.assert_frame_equal(frame,expected,check_dtype=False,atol=1e-7,rtol=1e-8)
    print(len(rows),'grid points checked')
