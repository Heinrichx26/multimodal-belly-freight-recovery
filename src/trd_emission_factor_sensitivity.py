"""Re-evaluate saved recovery plans across the OpenAP marginal-factor range."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "trd_main_method"
OUTPUT = ROOT / "results" / "trd_emission_factor_sensitivity"

FACTOR_CASES = {
    "OpenAP 10th percentile": 0.087,
    "OpenAP median": 0.106,
    "OpenAP 90th percentile": 0.150,
}


def read_latest_monthly() -> pd.DataFrame:
    paths = sorted(INPUT.glob("full_timeaware_20260716_month_*.csv"))
    if len(paths) != 12:
        raise FileNotFoundError(
            "Expected twelve latest time-aware monthly result files."
        )
    frame = pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True,
    )
    frame["comparison"] = frame["variant"]
    frame["target_feasible"] = (
        frame["target_feasible"].astype(str).str.lower().eq("true")
    )
    return frame


def bootstrap_mean(values: np.ndarray, seed: int = 20260715) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(20_000, len(values)))
    means = values[draws].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    monthly = read_latest_monthly()
    air = monthly[
        (monthly["comparison"] == "coordinated_air")
        & monthly["target_feasible"].astype(bool)
    ].set_index("month")
    multimodal = monthly[
        monthly["comparison"] == "coordinated_multimodal"
    ].set_index("month")
    months = air.index.intersection(multimodal.index).sort_values()
    air = air.loc[months]
    multimodal = multimodal.loc[months]

    rows: list[dict[str, object]] = []
    reference_factor = FACTOR_CASES["OpenAP median"]
    for case, factor in FACTOR_CASES.items():
        scale = factor / reference_factor
        air_emissions = air["variable_kgco2e"] * scale + air["fixed_road_kgco2e"]
        multimodal_emissions = (
            multimodal["variable_kgco2e"] * scale
            + multimodal["fixed_road_kgco2e"]
        )
        air_monthly_intensity = air_emissions / air["recovered_short_tons"]
        multimodal_monthly_intensity = (
            multimodal_emissions / multimodal["recovered_short_tons"]
        )
        paired_difference = (
            multimodal_monthly_intensity - air_monthly_intensity
        ).to_numpy(float)
        lower, upper = bootstrap_mean(paired_difference)
        air_intensity = float(air_emissions.sum() / air["recovered_short_tons"].sum())
        multimodal_intensity = float(
            multimodal_emissions.sum() / multimodal["recovered_short_tons"].sum()
        )
        rows.append(
            {
                "factor_case": case,
                "aircraft_kgco2e_per_tonne_km": factor,
                "common_months": len(months),
                "coordinated_air_kgco2e_per_recovered_short_ton": air_intensity,
                "coordinated_multimodal_kgco2e_per_recovered_short_ton": multimodal_intensity,
                "multimodal_minus_air_kgco2e_per_recovered_short_ton": (
                    multimodal_intensity - air_intensity
                ),
                "paired_monthly_difference_lower_95": lower,
                "paired_monthly_difference_upper_95": upper,
                "direction_preserved": upper < 0.0,
            }
        )

    result = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "emission_factor_sensitivity.csv", index=False)
    usable = bool(result["direction_preserved"].all() and len(months) == 11)
    report = [
        "# Aircraft marginal-factor sensitivity",
        "",
        f"Usable for the reported analysis: **{usable}**.",
        "",
        "The saved 24-hour/80% path assignments are re-evaluated over the OpenAP "
        "10th--90th percentile range. The comparison uses the eleven months in which "
        "both coordinated air and coordinated multimodal recovery attain the target.",
        "",
        result.to_string(index=False, float_format=lambda value: f"{value:.3f}" if isinstance(value, float) else str(value)),
        "",
    ]
    (OUTPUT / "emission_factor_sensitivity.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(result.to_string(index=False))
    if not usable:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
