from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def zip_status(path: Path) -> str:
    if path.suffix.lower() != ".zip":
        return "not_applicable"
    try:
        with zipfile.ZipFile(path) as archive:
            failed = archive.testzip()
            return "verified" if failed is None else f"failed:{failed}"
    except zipfile.BadZipFile:
        return "bad_zip"


def main() -> None:
    records = []
    for month in range(1, 13):
        path = DATA / "bts_on_time" / f"bts_on_time_2025_{month:02d}.zip"
        records.append(
            {
                "dataset": "Bureau of Transportation Statistics On-Time Performance",
                "period": f"2025-{month:02d}",
                "path": path.relative_to(ROOT).as_posix(),
                "source_url": (
                    "https://transtats.bts.gov/PREZIP/"
                    f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{month}.zip"
                ),
            }
        )
    path = DATA / "bts_on_time" / "bts_on_time_2026_01.zip"
    records.append(
        {
            "dataset": "Bureau of Transportation Statistics On-Time Performance",
            "period": "2026-01 boundary window",
            "path": path.relative_to(ROOT).as_posix(),
            "source_url": (
                "https://transtats.bts.gov/PREZIP/"
                "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2026_1.zip"
            ),
        }
    )
    for year, months in ((2024, range(1, 13)), (2025, range(1, 13))):
        for month in months:
            path = (
                DATA
                / "bts_t100_domestic_segment"
                / f"t100_domestic_segment_all_carriers_{year}_{month:02d}.zip"
            )
            records.append(
                {
                    "dataset": "Bureau of Transportation Statistics T-100 Domestic Segment",
                    "period": f"{year}-{month:02d}",
                    "path": path.relative_to(ROOT).as_posix(),
                    "source_url": (
                        "https://transtats.bts.gov/PREZIP/"
                        f"T_T100D_SEGMENT_ALL_CARRIER_{year}_{month}.zip"
                    ),
                }
            )
    records.extend(
        [
            {
                "dataset": "United States Environmental Protection Agency Emission Factors Hub",
                "period": "2025",
                "path": "data/emissions/epa_ghg_emission_factors_hub_2025.xlsx",
                "source_url": "https://www.epa.gov/climateleadership/ghg-emission-factors-hub",
            },
            {
                "dataset": "OurAirports airport locations",
                "period": "download snapshot",
                "path": "data/reference/ourairports_airports.csv",
                "source_url": "https://ourairports.com/data/airports.csv",
            },
            {
                "dataset": "Federal Aviation Administration Advisory Circular 120-27F",
                "period": "2019",
                "path": "sources/faa_ac_120_27f.pdf",
                "source_url": "https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-27F.pdf",
            },
            {
                "dataset": "OpenAP marginal emissions factor grid generated from OpenAP 2.6.0",
                "period": "model-generated",
                "path": "data/emissions/openap_marginal_factors.csv",
                "source_url": "https://github.com/TUDelft-CNS-ATM/openap",
            },
        ]
    )

    rows = []
    for record in records:
        path = ROOT / record["path"]
        rows.append(
            {
                **record,
                "exists": path.exists(),
                "bytes": path.stat().st_size if path.exists() else None,
                "sha256": sha256(path) if path.exists() else None,
                "integrity": zip_status(path) if path.exists() else "missing",
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(DATA / "open_data_manifest.csv", index=False)
    if not manifest["exists"].all() or manifest["integrity"].str.startswith("failed").any():
        raise SystemExit(2)
    print(
        f"MANIFEST WRITTEN: {len(manifest)} files, "
        f"{manifest['bytes'].sum() / 1024 ** 2:,.1f} MiB, all present",
        flush=True,
    )


if __name__ == "__main__":
    main()
