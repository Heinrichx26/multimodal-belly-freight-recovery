from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from threading import Lock

import pandas as pd
import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ONTIME = DATA / "bts_on_time"
T100 = DATA / "bts_t100_domestic_segment"
REF = DATA / "reference"

for directory in [ONTIME, T100, REF]:
    directory.mkdir(parents=True, exist_ok=True)

YEAR = 2025
MONTHS = list(range(1, 13))
WORKERS = 8
LOG_PATH = DATA / "download_progress.log"
PRINT_LOCK = Lock()

ONTIME_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
T100_FORM = "https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=&gnoyr_VQ=GEE"


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    with PRINT_LOCK:
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def download_stream(url: str, path: Path, label: str) -> int:
    if path.exists() and path.stat().st_size > 1024:
        log(f"SKIP {label}: already exists ({path.stat().st_size / 1_000_000:.1f} MB)")
        return path.stat().st_size
    tmp = path.with_suffix(path.suffix + ".part")
    log(f"START {label}: {url}")
    with requests.get(url, stream=True, timeout=240) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        done = 0
        last_report = 0
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done / total * 100
                        if pct - last_report >= 10 or done == total:
                            log(f"DOWNLOADING {label}: {done / 1_000_000:.1f}/{total / 1_000_000:.1f} MB ({pct:.0f}%)")
                            last_report = pct
                    elif done - last_report >= 10 * 1024 * 1024:
                        log(f"DOWNLOADING {label}: {done / 1_000_000:.1f} MB")
                        last_report = done
    tmp.replace(path)
    log(f"DONE {label}: {path.stat().st_size / 1_000_000:.1f} MB")
    return path.stat().st_size


def download_ontime(month: int) -> dict:
    path = ONTIME / f"bts_on_time_{YEAR}_{month:02d}.zip"
    url = ONTIME_URL.format(year=YEAR, month=month)
    size = download_stream(url, path, f"BTS On-Time {YEAR}-{month:02d}")
    return {
        "source": "BTS On-Time Performance",
        "year": YEAR,
        "month": month,
        "path": str(path),
        "bytes": size,
    }


def download_t100(month: int) -> dict:
    path = T100 / f"t100_domestic_segment_all_carriers_{YEAR}_{month:02d}.zip"
    if path.exists() and path.stat().st_size > 1024:
        log(f"SKIP T-100 {YEAR}-{month:02d}: already exists ({path.stat().st_size / 1_000_000:.1f} MB)")
        return {
            "source": "BTS T-100 Domestic Segment All Carriers",
            "year": YEAR,
            "month": month,
            "path": str(path),
            "bytes": path.stat().st_size,
        }

    session = requests.Session()
    log(f"START T-100 form {YEAR}-{month:02d}")
    page = session.get(T100_FORM, timeout=120)
    page.raise_for_status()
    soup = BeautifulSoup(page.text, "html.parser")
    form = soup.find("form", method="post")
    if form is None:
        raise RuntimeError("Could not find the BTS T-100 download form.")

    data = {}
    for item in form.find_all("input"):
        name = item.get("name")
        if name and (item.get("type") or "").lower() == "hidden":
            data[name] = item.get("value", "")

    data["cboYear"] = str(YEAR)
    data["cboPeriod"] = str(month)
    data["chkAllVars"] = "on"
    data["chkDownloadZip"] = "on"
    data["btnDownload"] = "Download"

    response = session.post(T100_FORM, data=data, timeout=300)
    response.raise_for_status()
    if not response.content.startswith(b"PK"):
        raise RuntimeError(f"T-100 month {month:02d} did not return a zip file.")

    tmp = path.with_suffix(path.suffix + ".part")
    log(f"WRITING T-100 {YEAR}-{month:02d}: {len(response.content) / 1_000_000:.1f} MB")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    log(f"DONE T-100 {YEAR}-{month:02d}: {path.stat().st_size / 1_000_000:.1f} MB")
    return {
        "source": "BTS T-100 Domestic Segment All Carriers",
        "year": YEAR,
        "month": month,
        "path": str(path),
        "bytes": path.stat().st_size,
    }


def download_reference() -> list[dict]:
    urls = {
        "ourairports_airports.csv": "https://davidmegginson.github.io/ourairports-data/airports.csv",
        "ourairports_runways.csv": "https://davidmegginson.github.io/ourairports-data/runways.csv",
    }
    rows = []
    for name, url in urls.items():
        path = REF / name
        size = download_stream(url, path, name)
        rows.append(
            {
                "source": "OurAirports",
                "year": "",
                "month": "",
                "path": str(path),
                "bytes": size,
            }
        )
    return rows


def main() -> None:
    LOG_PATH.write_text("", encoding="utf-8")
    log(f"BELLY-SHADOW open-data download started. Workers={WORKERS}; year={YEAR}; months={MONTHS}")
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(download_ontime, month) for month in MONTHS]
        futures += [executor.submit(download_t100, month) for month in MONTHS]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            log(f"RECORDED {row['source']} {row['year']}-{int(row['month']):02d}: {row['bytes'] / 1_000_000:.1f} MB")

    rows.extend(download_reference())
    manifest = pd.DataFrame(rows).sort_values(["source", "month"])
    manifest_path = DATA / "open_data_download_manifest_2025.csv"
    manifest.to_csv(manifest_path, index=False)

    log("DONE all downloads.")
    print(manifest.to_string(index=False))
    log(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
