"""Create reproducible annual summaries for the observed-execution audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "trd_execution_conditioned_audit"
TABLE = ROOT / "results" / "tables" / "tab_execution_conditioned_audit.tex"


def weighted_mean(frame: pd.DataFrame, column: str, weight: str = "demand_short_tons") -> float:
    values = pd.to_numeric(frame[column], errors="coerce")
    weights = pd.to_numeric(frame[weight], errors="coerce")
    return float(np.average(values, weights=weights))


def percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}\\%"


def write_table(summary: dict[str, object]) -> None:
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table = r"""\begin{table}[H]
    \centering
    \footnotesize
    \setlength{\tabcolsep}{3pt}
    \caption{Audit after applying observed flight arrival delays to recovery paths.}
    \label{tab:execution_conditioned_audit}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}L{0.43\textwidth}C{0.21\textwidth}C{0.24\textwidth}@{}}
    \toprule
    Metric & Scheduled timetable & Observed execution condition \\
    \midrule
    Months attaining the 80\%% target within 24 hours & \textbf{%s/12} & \textbf{%s/12} \\
    Exposure-weighted maximum recovery & \textbf{%s} & \textbf{%s} \\
    Recovery intensity (kg CO$_2$e/short ton) & %s & %s \\
    Candidate paths retained & 100.0\%% & \textbf{%s--%s} \\
    Median monthly arrival delay (minutes) & -- & %s \\
    Median monthly 90th-percentile arrival delay (minutes) & -- & %s \\
    \midrule
    Change in intensity after observed delays & \multicolumn{2}{c}{%s} \\
    \bottomrule
    \end{tabular*}
    \par\smallskip Higher recovery and lower intensity indicate a stronger operating point. The observed-execution column applies positive arrival delays from the Bureau of Transportation Statistics On-Time Performance records to candidate operated flights and covers path timing; cargo loading and completed recovery remain outside this audit.
    \end{table}
    """ % (
        int(summary["scheduled_target_feasible_months"]),
        int(summary["execution_conditioned_target_feasible_months"]),
        percent(float(summary["scheduled_weighted_maximum_recovery_rate"])),
        percent(float(summary["execution_conditioned_weighted_maximum_recovery_rate"])),
        f"{float(summary['scheduled_weighted_intensity']):.2f}",
        f"{float(summary['execution_conditioned_weighted_intensity']):.2f}",
        percent(float(summary["minimum_arc_share"])),
        percent(float(summary["maximum_arc_share"])),
        f"{float(summary['median_monthly_arrival_delay']):.1f}",
        f"{float(summary['median_monthly_p90_arrival_delay']):.1f}",
        f"{100 * float(summary['intensity_change_fraction']):+.2f}\\%",
    )
    TABLE.write_text(table, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an execution-conditioned audit")
    parser.add_argument("--input", required=True, help="Monthly audit CSV")
    parser.add_argument("--label", default="full_year")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if frame.empty:
        raise ValueError("The audit CSV is empty")
    demand = frame["demand_short_tons"].astype(float)
    summary: dict[str, object] = {
        "months": int(len(frame)),
        "scheduled_target_feasible_months": int(frame["scheduled_target_feasible"].astype(bool).sum()),
        "execution_conditioned_target_feasible_months": int(
            frame["execution_conditioned_target_feasible"].astype(bool).sum()
        ),
        "scheduled_solver_success_months": int(frame["scheduled_solver_success"].astype(bool).sum()),
        "execution_conditioned_solver_success_months": int(
            frame["execution_conditioned_solver_success"].astype(bool).sum()
        ),
        "scheduled_weighted_maximum_recovery_rate": weighted_mean(
            frame, "scheduled_maximum_recovery_rate"
        ),
        "execution_conditioned_weighted_maximum_recovery_rate": weighted_mean(
            frame, "execution_conditioned_maximum_recovery_rate"
        ),
        "scheduled_weighted_intensity": weighted_mean(
            frame, "scheduled_kgco2e_per_recovered_short_ton"
        ),
        "execution_conditioned_weighted_intensity": weighted_mean(
            frame, "execution_conditioned_kgco2e_per_recovered_short_ton"
        ),
        "minimum_arc_share": float(frame["execution_conditioned_arc_share"].min()),
        "median_arc_share": float(frame["execution_conditioned_arc_share"].median()),
        "maximum_arc_share": float(frame["execution_conditioned_arc_share"].max()),
        "median_monthly_arrival_delay": float(frame["arr_delay_median_minutes"].median()),
        "median_monthly_p90_arrival_delay": float(frame["arr_delay_p90_minutes"].median()),
    }
    summary["intensity_change_fraction"] = (
        float(summary["execution_conditioned_weighted_intensity"])
        / float(summary["scheduled_weighted_intensity"])
        - 1.0
    )
    summary["all_target_months_feasible_after_delays"] = (
        summary["execution_conditioned_target_feasible_months"] == summary["months"]
    )
    summary["all_solver_runs_successful"] = (
        summary["scheduled_solver_success_months"] == summary["months"]
        and summary["execution_conditioned_solver_success_months"] == summary["months"]
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.label}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    write_table(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
