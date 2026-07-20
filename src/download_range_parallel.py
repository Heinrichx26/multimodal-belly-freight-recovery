from __future__ import annotations

import argparse
import concurrent.futures
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests


def download_part(url: str, start: int, end: int, path: Path) -> tuple[int, int]:
    response = requests.get(
        url,
        headers={"Range": f"bytes={start}-{end}"},
        timeout=(30, 180),
    )
    response.raise_for_status()
    expected = end - start + 1
    if response.status_code != 206 or len(response.content) != expected:
        raise RuntimeError(
            f"Invalid range response for {start}-{end}: status={response.status_code}, "
            f"bytes={len(response.content)}, expected={expected}"
        )
    path.write_bytes(response.content)
    return start, expected


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel HTTP range downloader")
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--part-mb", type=int, default=1)
    parser.add_argument("--verify-zip", action="store_true")
    args = parser.parse_args()

    head = requests.head(args.url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    part_size = args.part_mb * 1024 * 1024
    part_count = math.ceil(size / part_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="range_download_", dir=args.output.parent) as temp_name:
        temp = Path(temp_name)
        jobs = []
        for index in range(part_count):
            start = index * part_size
            end = min(size - 1, start + part_size - 1)
            jobs.append((start, end, temp / f"{index:06d}.part"))
        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(download_part, args.url, start, end, path) for start, end, path in jobs]
            for future in concurrent.futures.as_completed(futures):
                _, count = future.result()
                completed += count
                print(f"DOWNLOADED {completed / size:.1%}", flush=True)

        temporary_output = args.output.with_suffix(args.output.suffix + ".assembling")
        with temporary_output.open("wb") as destination:
            for _, _, part in jobs:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination)
        if temporary_output.stat().st_size != size:
            raise RuntimeError("Assembled file size does not match the server Content-Length")
        temporary_output.replace(args.output)

    if args.verify_zip:
        with zipfile.ZipFile(args.output) as archive:
            failed = archive.testzip()
            if failed is not None:
                raise RuntimeError(f"ZIP integrity check failed at {failed}")
            print(f"ZIP VERIFIED: {len(archive.infolist())} entries", flush=True)


if __name__ == "__main__":
    main()
