"""Causal local research replay of Leica prism motion from NTU VIRAL.

Nguyen et al., doi:10.1177/02783649211052312, CC BY-NC-SA 4.0.
Use ground_truth/<name>/ground_truth.csv files saved as <name>.csv from
Yuan-Shenghai/NTU-VIRAL-DATASET revision 4a1b869551e7baff1eb6157a61c2f5c3e3d5ffbd.
Position is measured at the prism; the orientation fields are placeholders.
"""

from __future__ import annotations

import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from torch import Tensor
import torch

BANK = "319402f9e5c0a76d6a4f9a8f05168a8d8cd00ec386f1e1b01e7c306fc3298f67"
NAMES = tuple(
    f"{site}_0{i}" for site in ("eee", "nya", "rtp", "sbs", "spms", "tnp") for i in (1, 2, 3)
)
HEADER = [
    "%time",
    "field.header.seq",
    "field.header.stamp",
    *["field.pose.position." + k for k in "xyz"],
    *["field.pose.orientation." + k for k in "xyzw"],
]
NS = 1_000_000_000


def tracks(raw: bytes) -> tuple[list[tuple[Tensor, Tensor]], dict]:
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    if next(reader, None) != HEADER:
        raise ValueError("Unexpected prism columns")
    keep: list[list[str]] = []
    duplicates = 0
    for row in reader:
        if len(row) != len(HEADER):
            raise ValueError("Wrong field count")
        if keep and keep[-1] == row:
            duplicates += 1
            continue
        keep.append(row)
    if len(keep) < 3:
        raise ValueError("Insufficient samples")
    received = np.array([int(r[0]) for r in keep], dtype=np.int64)
    t = np.array([int(r[2]) for r in keep], dtype=np.int64)
    xyz = np.array([[float(r[3]), float(r[5]), -float(r[4])] for r in keep], dtype=np.float64)
    if (
        (np.diff(t) <= 0).any()
        or (np.diff(received) <= 0).any()
        or (received < t).any()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid prism timing or positions")
    gaps = np.maximum(np.diff(received), np.diff(t)) > NS // 4
    cuts = np.r_[0, np.flatnonzero(gaps) + 1, len(received)]
    parts = []
    skipped = 0
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        rx = received[a:b] - received[a]
        ticks = np.arange(900_000_000, rx[-1] + 1, NS, dtype=np.int64)
        if len(ticks) < 3:
            skipped += 1
            continue
        # Use the last available fix, even if a newer measurement arrives late.
        indices = (
            np.searchsorted(
                rx, ticks[:, None] - np.array([0, 150_000_000, 300_000_000]), side="right"
            )
            - 1
        )
        i, j, k = indices.T
        j = np.minimum(j, i - 1)
        k = np.minimum(k, j - 1)
        if k.min() < 0 or (rx[i] > ticks).any():
            raise ValueError("Incomplete prism history")
        pos = xyz[a:b] - xyz[a]
        clock = t[a:b]

        def velocity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            dt = (clock[right] - clock[left]) / NS
            return np.asarray((pos[right] - pos[left]) / dt[:, None])

        sample = np.c_[pos[i], velocity(j, i), velocity(k, j)]
        elapsed = np.diff(clock[i])[1:] / NS
        parts.append((torch.tensor(sample, dtype=torch.float32), torch.from_numpy(elapsed)))
    if not parts:
        raise ValueError("No complete forecast segment")
    return parts, dict(
        samples=len(keep),
        duplicates=duplicates,
        gaps=int(gaps.sum()),
        skipped=skipped,
        first=int(t[0]),
        last=int(t[-1]),
        segments=len(parts),
        position_hash=sha256(xyz.tobytes()).hexdigest(),
        forecasts=sum(len(dt) for _, dt in parts),
    )


def audit(folder: Path, known: set[str]) -> tuple[dict[str, tuple[Tensor, Tensor]], dict]:
    files = {p.stem: p for p in folder.glob("*.csv")}
    if set(files) != set(NAMES) or any(p.stat().st_size > 2_000_000 for p in files.values()):
        raise ValueError("Expected the 18 public CSVs")
    hashes = {k: sha256(files[k].read_bytes()).hexdigest() for k in NAMES}
    if (
        len(set(hashes.values())) != 18
        or set(hashes.values()) & known
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BANK
    ):
        raise ValueError("Unknown or repeated NTU file")
    clocks: list[tuple[int, int]] = []
    seen = set(known)
    records = {}
    sources = {}
    for name in NAMES:
        parts, meta = tracks(files[name].read_bytes())
        if meta["position_hash"] in seen or any(
            meta["first"] <= b and a <= meta["last"] for a, b in clocks
        ):
            raise ValueError("Duplicate positions or overlapping clocks")
        seen.add(meta["position_hash"])
        clocks.append((meta["first"], meta["last"]))
        sources[name] = dict(**meta, raw=hashes[name])
        for i, pair in enumerate(parts):
            records[f"{name}/{i}"] = pair
    return records, sources
