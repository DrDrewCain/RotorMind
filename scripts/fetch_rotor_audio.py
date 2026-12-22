"""Fetch ~174 MB of public Olympus audio for scripts.rotor_presence.

Marzena Mięsikowska, Kielce University of Technology. CC BY 4.0,
https://doi.org/10.5281/zenodo.15190811. Read fixed ranges from six
aircraft archives. No entire archive or full-recording checksums are claimed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZipFile, ZipInfo

import requests

from .rotor_presence import PLAN, verify_ranges

BASE = "https://zenodo.org/records/15190811/files/"
ARCHIVES = {
    1: ("X4_D1_MATRICE300.zip", 425563898),
    2: ("X4_D2_MAVIC3.zip", 455654436),
    3: ("X4_D3_MavicAir2S.zip", 529344565),
    14: ("X6_D14_S900.zip", 741304975),
    15: ("X6_D15_X6D.zip", 849589174),
    16: ("X6_D16_Y6.zip", 815563181),
}


def download(path: Path, aircraft: int, start: int, stop: int) -> None:
    name, total = ARCHIVES[aircraft]
    if not 0 <= start < stop <= total or stop - start > 458000:
        raise ValueError("Invalid archive range")
    if path.exists():
        if path.stat().st_size != stop - start:
            raise ValueError("Truncated local range")
        return
    with requests.get(
        BASE + name, headers={"Range": f"bytes={start}-{stop-1}"}, stream=True, timeout=(15, 60)
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{total}"
        ):
            raise ValueError("Missing or wrong byte range")
        with NamedTemporaryFile(dir=path.parent, delete=False) as target:
            tmp = Path(target.name)
            try:
                for data in response.iter_content(65536):
                    target.write(data)
                    if target.tell() > stop - start:
                        raise ValueError("Range too large")
                if target.tell() != stop - start:
                    raise ValueError("Truncated range")
                target.flush()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    sleep(0.65)


def take_number(item: ZipInfo) -> int:
    name = Path(item.filename).stem.lower().removesuffix("_sekwencja")
    return int(name.split("_")[-1])


def plan(folder: Path) -> bytes:
    rows = []
    for num, (name, size) in ARCHIVES.items():
        index = folder / f"{num}.index"
        download(index, num, size - 65536, size)
        groups: dict[str, list[ZipInfo]] = defaultdict(list)
        with ZipFile(index) as source:
            for item in source.infolist():
                key = Path(item.filename).name.lower()
                if key.endswith(".wav"):
                    groups["_".join(key.split("_")[3:5])].append(item)
        for group, items in groups.items():
            for k, item in enumerate(sorted(items, key=take_number)):
                if num in (1, 2, 3) and k % 5 >= 2:
                    continue
                start = item.header_offset + size - 65536
                rows.append(
                    dict(
                        archive=name,
                        source_size=size,
                        aircraft=num,
                        group=group,
                        filename=item.filename,
                        start=start,
                        stop=start + 458000,
                        crc=item.CRC,
                        speech="sekwenc" in item.filename.lower(),
                        ordinal=k,
                    )
                )
    data = json.dumps(rows, indent=2).encode()
    if sha256(data).hexdigest() != PLAN:
        raise ValueError("Unrecognized source layout")
    return data


def fetch(folder: Path) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    data = plan(folder)
    path = folder / "plan.json"
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Existing selection differs")
    path.write_bytes(data)
    rows = json.loads(data)
    for row in rows:
        sub = folder / str(row["aircraft"])
        sub.mkdir(exist_ok=True)
        download(sub / (str(row["crc"]) + ".range"), row["aircraft"], row["start"], row["stop"])
    verify_ranges(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
