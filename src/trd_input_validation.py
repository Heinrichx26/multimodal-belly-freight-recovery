"""Validate public-data proxies used by the disruption-recovery model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_input_validation"


def validation_row(
    year: int,
    month: int,
    grid: pd.DataFrame,
) -> dict[str, float | int]:
    previous_year, previous_month = base.prior_period(year, month)
    previous, _ = base.read_t100_service(previous_year, previous_month, grid)
    current, _ = base.read_t100_service(year, month, grid)
    keys = ["UNIQUE_CARRIER", "ORIGIN", "DEST"]
    keep_previous = keys + [
        "departures",
        "cargo_lb_per_departure",
        "raw_residual_payload_lb",
    ]
    keep_current = keys + [
        "departures",
        "cargo_lb_per_departure",
        "raw_residual_payload_lb",
    ]
    merged = previous[keep_previous].merge(
        current[keep_current],
        on=keys,
        how="inner",
        suffixes=("_previous", "_current"),
    )
    merged = merged[
        (merged["departures_previous"] > 0)
        & (merged["departures_current"] > 0)
        & merged["cargo_lb_per_departure_previous"].notna()
        & merged["cargo_lb_per_departure_current"].notna()
    ].copy()
    actual = merged["cargo_lb_per_departure_current"].to_numpy(float)
    predicted = merged["cargo_lb_per_departure_previous"].to_numpy(float)
    weights = merged["departures_current"].to_numpy(float)
    absolute_error = np.abs(predicted - actual)
    total_actual = float(np.sum(actual * weights))
    rank_correlation = float(
        pd.Series(predicted).corr(pd.Series(actual), method="spearman")
    )
    order = np.argsort(-predicted)
    top_n = max(1, int(np.ceil(0.10 * len(merged))))
    top_actual_share = float(
        np.sum(actual[order[:top_n]] * weights[order[:top_n]]) / total_actual
        if total_actual > 0
        else np.nan
    )
    current_positive_departures = float(
        current.loc[current["raw_residual_payload_lb"] > 0, "departures"].sum()
    )
    current_departures = float(current["departures"].sum())
    return {
        "year": year,
        "month": month,
        "matched_route_carrier_cells": int(len(merged)),
        "spearman_previous_to_current": rank_correlation,
        "weighted_mae_lb_per_departure": float(
            np.sum(absolute_error * weights) / np.sum(weights)
        ),
        "weighted_wape": float(
            np.sum(absolute_error * weights) / total_actual
            if total_actual > 0
            else np.nan
        ),
        "top_10pct_previous_actual_cargo_share": top_actual_share,
        "positive_raw_residual_departure_share": (
            current_positive_departures / current_departures
            if current_departures > 0
            else np.nan
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate public-data inputs for recovery modeling")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--months", default="1-12")
    args = parser.parse_args()
    months = base.parse_months(args.months)
    factors = base.read_epa_factors()
    grid = base.build_openap_factor_grid(factors)
    rows = [validation_row(args.year, month, grid) for month in months]
    frame = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / "monthly_validation.csv", index=False)
    factor_summary = pd.DataFrame(
        [
            {
                "reference": "EPA aircraft attributional factor",
                "kgco2e_per_tonne_km": factors.aircraft_kgco2e_per_tonne_km,
                "definition": "Average aircraft factor used for the attributional reference view",
            },
            {
                "reference": "OpenAP marginal factor median",
                "kgco2e_per_tonne_km": float(grid["marginal_kgco2e_per_tonne_km"].median()),
                "definition": "Marginal mass effect used by the consequential view",
            },
            {
                "reference": "OpenAP marginal factor 10th percentile",
                "kgco2e_per_tonne_km": float(grid["marginal_kgco2e_per_tonne_km"].quantile(0.10)),
                "definition": "Range check across supported aircraft proxies and distances",
            },
            {
                "reference": "OpenAP marginal factor 90th percentile",
                "kgco2e_per_tonne_km": float(grid["marginal_kgco2e_per_tonne_km"].quantile(0.90)),
                "definition": "Range check across supported aircraft proxies and distances",
            },
        ]
    )
    factor_summary.to_csv(RESULTS / "emission_factor_reference_check.csv", index=False)
    screening = {
        "months": len(frame),
        "median_spearman": float(frame["spearman_previous_to_current"].median()),
        "median_weighted_wape": float(frame["weighted_wape"].median()),
        "median_top_10pct_actual_share": float(
            frame["top_10pct_previous_actual_cargo_share"].median()
        ),
        "minimum_positive_raw_residual_departure_share": float(
            frame["positive_raw_residual_departure_share"].min()
        ),
    }
    pd.Series(screening).to_json(RESULTS / "screening.json", indent=2)
    print(frame.to_string(index=False))
    print(pd.Series(screening).to_string())


if __name__ == "__main__":
    main()
