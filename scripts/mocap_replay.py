"""Independent route-free checks using all April 14 quadrotor logs, Zenodo 7814818.

Use only the motion capture clock, validity flag and measured positions.
No trajectories, steering, sensor fusion estimates or activity labels.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from .flight_jepa import load_shadow
from .recorded_direction import evaluate_streams

PREFIX = "20220414_researchData/flight_data/"
BANK = "459071b3a73196e316483b6495fd47a2cfdea143be640911d51a1b696cb49540"
NAMES = tuple(f"test{i}_bbg.csv" for i in range(23))


def verify(folder: Path) -> list[bytes]:
    """Check all members before yielding the first forecast."""
    if folder.is_dir():
        if {p.name for p in folder.glob("*_bbg.csv")} != set(NAMES):
            raise ValueError("Expected all April 14 logs")
        rows = [(folder / n).read_bytes() for n in NAMES]
    else:
        with ZipFile(folder) as data:
            names = [
                i.filename
                for i in data.infolist()
                if i.filename.startswith(PREFIX) and i.filename.endswith("_bbg.csv")
            ]
            if sorted(names) != sorted(PREFIX + n for n in NAMES):
                raise ValueError("Missing or duplicated April 14 logs")
            if any(data.getinfo(n).file_size > 64_000_000 for n in names):
                raise ValueError("Unexpected motion log size")
            rows = [data.read(PREFIX + n) for n in NAMES]
    hashes = [sha256(b).digest() for b in rows]
    if len(set(hashes)) != len(NAMES) or sha256(b"".join(hashes)).hexdigest() != BANK:
        raise ValueError("Unexpected or repeated motion data")
    return rows


def samples(block: np.ndarray) -> Tensor:
    """Resample at the last available reading. No interpolation into the future."""
    t = block[:, 0]
    index = np.searchsorted(t, np.arange(t[0] + 360000, t[-1] + 1, 1000000), side="right") - 1
    if (np.abs(np.diff(t[index]) - 1000000) > 30000).any():
        raise ValueError("Outside forecast clock tolerance")
    xyz = block[:, [2, 3, 1]] * np.array([1.0, -1.0, -1.0])

    def trailing(i: np.ndarray) -> np.ndarray:
        return np.asarray(np.searchsorted(t, t[i] - 150000, side="right") - 1)

    def velocity(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        if (j < 0).any() or (j >= i).any():
            raise ValueError("Incomplete past measurements")
        return np.asarray((xyz[i] - xyz[j]) * (1000000 / (t[i] - t[j]))[:, None])

    # The first two trailing intervals can take slightly over 300 ms.
    prev = trailing(index)
    earlier = trailing(prev)
    if len(index) and earlier[0] < 0:
        index, prev, earlier = index[1:], prev[1:], earlier[1:]
    return torch.tensor(
        np.c_[xyz[index], velocity(index, prev), velocity(prev, earlier)], dtype=torch.float32
    )


def tracks(d: np.ndarray) -> Iterator[Tensor]:
    if d.ndim != 2 or d.shape[1] != 5 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("Invalid motion capture fields")
    gaps = np.diff(d[:, 0])
    if (gaps <= 0).any() or not np.isin(d[:, 4], [0, 1]).all():
        raise ValueError("Invalid clock or tracking flag")
    airborne = (d[:, 4] == 1) & (d[:, 3] <= -0.2)
    edges = np.flatnonzero((gaps > 30000) | (airborne[1:] != airborne[:-1])) + 1
    for segment in np.split(d, edges):
        if segment[0, 4] != 1 or segment[0, 3] > -0.2 or segment[-1, 0] - segment[0, 0] < 2360000:
            continue
        x = samples(segment)
        if len(x) >= 3:
            yield x


def streams(folder: Path) -> Iterator[tuple[str, list[Tensor]]]:
    for name, blob in zip(NAMES, verify(folder), strict=True):
        fields = blob.split(b"\n", 1)[0].decode().strip().split(", ")
        cols = (14, 2, 3, 4, 9)
        if [fields[i] for i in cols] != ["time_Since_Epoch_us", "x", "y", "z", "trackingValid"]:
            raise ValueError("Unexpected motion capture columns")
        d = np.loadtxt(BytesIO(blob), skiprows=1, delimiter=",", usecols=cols)
        yield name, list(tracks(d))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("euroc", "model", "records", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = load_shadow(args.model, args.euroc)
    evaluate_streams(
        net, args.model, "indoor-mocap-april14", streams(args.records), len(NAMES), args.out
    )


if __name__ == "__main__":
    main()
