"""Assemble external public-data validation outputs into one summary table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "trd_external_validation"
TABLE = ROOT / "results" / "tables" / "tab_external_validation.tex"


def metric(path: Path, check: str, statistic: str) -> float:
    frame = pd.read_csv(path)
    row = frame[(frame["check"] == check) & (frame["statistic"] == statistic)]
    if len(row) != 1:
        raise ValueError(f"Expected one row for {check!r} / {statistic!r} in {path}")
    return float(row.iloc[0]["value"])


def summary_rows() -> list[dict[str, object]]:
    airport = RESULTS / "external_validation"
    faa = RESULTS / "external_validation" / "faa_airport_triangulation_summary.csv"
    faa_top = RESULTS / "external_validation" / "faa_top_airport_exposure.csv"
    form41 = RESULTS / "external_validation" / "form41_triangulation_summary.csv"

    faa_frame = pd.read_csv(faa)
    faa_top_frame = pd.read_csv(faa_top)
    form_frame = pd.read_csv(form41).set_index("metric")

    def faa_value(side: str, column: str) -> float:
        row = faa_frame[faa_frame["side"] == side]
        if len(row) != 1:
            raise ValueError(f"Expected one FAA row for {side}")
        return float(row.iloc[0][column])

    top25 = faa_top_frame[faa_top_frame["top_airport_count"] == 25]
    if len(top25) != 1:
        raise ValueError("Expected one FAA top-25 row")

    return [
        {
            "external_check": "SFO airport report--T-100 passenger-service cargo",
            "statistic": "Spearman correlation",
            "value": metric(airport / "sfo_operational_validation_summary.csv", "Airport cargo report vs. T-100 SFO belly cargo", "Spearman correlation"),
            "interpretation": "Airport-level rank agreement",
        },
        {
            "external_check": "SFO airport report--T-100 passenger-service cargo",
            "statistic": "Log correlation",
            "value": metric(airport / "sfo_operational_validation_summary.csv", "Airport cargo report vs. T-100 SFO belly cargo", "Log correlation"),
            "interpretation": "Airport-level scale agreement",
        },
        {
            "external_check": "DTW airport report--T-100 all-aircraft cargo",
            "statistic": "Spearman correlation",
            "value": metric(airport / "dtw_airport_validation_summary.csv", "DTW airport report vs. T-100 all-aircraft cargo", "Spearman correlation"),
            "interpretation": "Airport-level rank agreement",
        },
        {
            "external_check": "DTW airport report--T-100 all-aircraft cargo",
            "statistic": "Log correlation",
            "value": metric(airport / "dtw_airport_validation_summary.csv", "DTW airport report vs. T-100 all-aircraft cargo", "Log correlation"),
            "interpretation": "Airport-level scale agreement",
        },
        {
            "external_check": "SFO high-cargo months",
            "statistic": "Exposure-to-flight lift",
            "value": metric(airport / "sfo_operational_validation_summary.csv", "High airport-cargo months", "Exposure-to-flight lift"),
            "interpretation": "Exposure concentration",
        },
        {
            "external_check": "DTW high-cargo months",
            "statistic": "Exposure-to-flight lift",
            "value": metric(airport / "dtw_airport_validation_summary.csv", "High DTW airport-cargo months", "Exposure-to-flight lift"),
            "interpretation": "Exposure concentration",
        },
        {
            "external_check": "FAA cargo activity at origin airports",
            "statistic": "Exposure share",
            "value": faa_value("origin", "positive_faa_exposure_share"),
            "interpretation": "National airport coverage",
        },
        {
            "external_check": "FAA cargo activity at destination airports",
            "statistic": "Exposure share",
            "value": faa_value("destination", "positive_faa_exposure_share"),
            "interpretation": "National airport coverage",
        },
        {
            "external_check": "FAA top-25 cargo airports",
            "statistic": "Exposure share",
            "value": float(top25.iloc[0]["exposure_share"]),
            "interpretation": "National concentration",
        },
        {
            "external_check": "Form 41 positive-revenue cells",
            "statistic": "Exposure share",
            "value": float(form_frame.loc["positive_exposure_share", "value"]),
            "interpretation": "Carrier-period coverage",
        },
        {
            "external_check": "Form 41 exposure--revenue association",
            "statistic": "Spearman / log correlation",
            "value": f"{float(form_frame.loc['spearman', 'value']):.3f} / {float(form_frame.loc['log_pearson', 'value']):.3f}",
            "interpretation": "Carrier-period consistency",
        },
    ]


def write_table(rows: list[dict[str, object]]) -> None:
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{External operational triangulation of cargo exposure.}",
        r"\label{tab:external_validation}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}L{0.47\textwidth}L{0.20\textwidth}C{0.10\textwidth}L{0.17\textwidth}@{}}",
        r"\toprule",
        r"External check & Statistic & Value & Interpretation \\",
        r"\midrule",
    ]
    for row in rows:
        value = row["value"]
        rendered = f"{value:.3f}" if isinstance(value, float) else str(value)
        lines.append(
            f"{row['external_check']} & {row['statistic']} & \\textbf{{{rendered}}} & {row['interpretation']} "
            + r"\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\par\smallskip The airport checks use 2025 monthly reports; FAA landed-weight data use calendar-year 2024; Form 41 covers January--September 2025. These records validate structural patterns and do not represent realized shipment loading or recovery acceptance.",
            r"\end{table}",
            "",
        ]
    )
    TABLE.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = summary_rows()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "external_validation_summary.csv", index=False)
    write_table(rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
