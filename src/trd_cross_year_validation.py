"""Validate the cargo-exposure proxy across adjacent calendar years."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import trd_multimodal_recovery as base


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_cross_year_validation"


def parse_months(text: str) -> list[int]:
    if text.lower() == "all":
        return list(range(1, 13))
    values: list[int] = []
    for token in text.split(","):
        if "-" in token:
            start, end = (int(value) for value in token.split("-", 1))
            values.extend(range(start, end + 1))
        else:
            values.append(int(token))
    return sorted(set(values))


def validate_month(
    reference_year: int,
    current_year: int,
    month: int,
    grid: pd.DataFrame,
) -> dict[str, float | int]:
    reference, _ = base.read_t100_service(reference_year, month, grid)
    current, _ = base.read_t100_service(current_year, month, grid)
    keys = ["UNIQUE_CARRIER", "ORIGIN", "DEST"]
    columns = keys + ["departures", "cargo_lb_per_departure"]
    merged = reference[columns].merge(
        current[columns], on=keys, how="inner", suffixes=("_reference", "_current")
    )
    merged = merged[
        (merged["departures_reference"] > 0)
        & (merged["departures_current"] > 0)
        & merged["cargo_lb_per_departure_reference"].notna()
        & merged["cargo_lb_per_departure_current"].notna()
    ].copy()
    actual = merged["cargo_lb_per_departure_current"].to_numpy(float)
    predicted = merged["cargo_lb_per_departure_reference"].to_numpy(float)
    weights = merged["departures_current"].to_numpy(float)
    total_actual = float(np.sum(actual * weights))
    absolute_error = np.abs(predicted - actual)
    order = np.argsort(-predicted)
    top_n = max(1, int(np.ceil(0.10 * len(merged))))
    top_share = (
        float(np.sum(actual[order[:top_n]] * weights[order[:top_n]]) / total_actual)
        if total_actual > 0
        else np.nan
    )
    return {
        "reference_year": reference_year,
        "current_year": current_year,
        "month": month,
        "matched_route_carrier_cells": int(len(merged)),
        "spearman_reference_to_current": float(
            pd.Series(predicted).corr(pd.Series(actual), method="spearman")
        ),
        "weighted_mae_lb_per_departure": float(
            np.sum(absolute_error * weights) / np.sum(weights)
        ),
        "weighted_wape": float(
            np.sum(absolute_error * weights) / total_actual
            if total_actual > 0
            else np.nan
        ),
        "top_10pct_reference_actual_cargo_share": top_share,
        "reference_weighted_cargo_lb": float(
            np.sum(predicted * weights)
        ),
        "current_weighted_cargo_lb": total_actual,
        "current_to_reference_weighted_cargo_ratio": float(
            total_actual / np.sum(predicted * weights)
            if np.sum(predicted * weights) > 0
            else np.nan
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-year T-100 exposure validation")
    parser.add_argument("--reference-year", type=int, default=2024)
    parser.add_argument("--current-year", type=int, default=2025)
    parser.add_argument("--months", default="all")
    parser.add_argument("--label", default="cross_year")
    args = parser.parse_args()

    months = parse_months(args.months)
    if not months or any(month < 1 or month > 12 for month in months):
        raise ValueError("months must be between 1 and 12")
    factors = base.read_epa_factors()
    grid = base.build_openap_factor_grid(factors)
    rows = []
    for month in months:
        print(f"START {args.reference_year}->{args.current_year} month={month:02d}", flush=True)
        rows.append(validate_month(args.reference_year, args.current_year, month, grid))
        print(f"DONE month={month:02d}", flush=True)

    frame = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f"{args.label}_monthly.csv", index=False)
    screening = {
        "months": int(len(frame)),
        "median_spearman": float(frame["spearman_reference_to_current"].median()),
        "median_weighted_wape": float(frame["weighted_wape"].median()),
        "median_top_10pct_actual_share": float(
            frame["top_10pct_reference_actual_cargo_share"].median()
        ),
        "minimum_matched_cells": int(frame["matched_route_carrier_cells"].min()),
    }
    (RESULTS / f"{args.label}_screening.json").write_text(
        json.dumps(screening, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))
    print(json.dumps(screening, indent=2))


if __name__ == "__main__":
    main()
