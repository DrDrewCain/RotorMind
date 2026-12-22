"""KIOS recorded-flight transfer, nominal 10 Hz with whole-second timestamps.

Grigoriou, Souli, Kardaras & Kolios, https://doi.org/10.5281/zenodo.13682870
and Palamas & Kolios, https://doi.org/10.5281/zenodo.7643456 (CC BY 4.0).
Keep the original two CSV files in external/prospect19 as <record number>.csv.
Use 7643456 for sensor-convention and overlap checks only. Do not substitute
later derived records containing synthetic augmentations.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from .inertial_stream import Windows, Stream, join, rotate, windows
from .miluv_field import known_motion
from .px4_instruments import keys
from .recorded_eval import rotation_matrix
from .recorded_words import digest
from .update_trial import passes

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/kios-field.json"


def clocks(t: np.ndarray) -> Iterator[tuple[int, int]]:
    """Maximal runs of complete adjacent seconds. Exclude partial edge bins."""
    if (
        t.ndim != 1
        or not len(t)
        or not np.isfinite(t).all()
        or not np.equal(t, np.floor(t)).all()
        or (np.diff(t) < 0).any()
    ):
        raise ValueError("Invalid KIOS time")
    seconds, starts, sizes = np.unique(t, return_index=True, return_counts=True)
    full = np.flatnonzero(sizes == 10)
    cuts = np.flatnonzero((np.diff(full) != 1) | (np.diff(seconds[full]) != 1)) + 1
    for run in np.split(full, cuts):
        if len(run) >= 3:
            yield int(starts[run[0]]), int(starts[run[-1]] + 10)


def segments(t: np.ndarray, blocked: set[int] | None = None) -> Iterator[tuple[int, int]]:
    """Split before binning so a clock reset cannot join disjoint observations."""
    dt = np.diff(t)
    mask = np.isin(t, list(blocked or ()))
    cuts = np.flatnonzero((dt < 0) | (dt > 1) | (mask[1:] != mask[:-1])) + 1
    start = 0
    for end in [*cuts.tolist(), len(t)]:
        if end > start and mask[start]:
            start = end
            continue
        for a, b in clocks(t[start:end]):
            yield start + a, start + b
        start = end


def convert(data: np.ndarray) -> Tensor:
    if data.shape != (len(data), 13) or not len(data) or not np.isfinite(data).all():
        raise ValueError("Missing KIOS telemetry")
    x = torch.tensor(data, dtype=torch.float32)
    v = rotate(x[:, :3])
    q = x[:, [6, 3, 4, 5]]
    norms = q.norm(dim=1, keepdim=True)
    if (norms - 1).abs().max() > 0.005:
        raise ValueError("Invalid KIOS orientation")
    r = rotation_matrix(q / norms)
    up = rotate(r[:, :, 2])
    rate = rotate((r @ x[:, 7:10, None]).squeeze(2))
    acceleration = rotate(x[:, 10:13])
    return torch.cat([v, up, rate, acceleration], 1)


def nominal(x: Tensor) -> Windows:
    """Last observed sample, never fill with the next tick. No extra scored points."""
    if x.shape != (len(x), 12) or len(x) < 21 or not x.isfinite().all():
        raise ValueError("Incomplete KIOS measurements")
    grid = x.repeat_interleave(20, dim=0)
    return windows(grid, grid.new_zeros(len(grid), 2), 200)


def read(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig") as source:
        header = source.readline().strip().split(";")
        names = ["flight", "seq", "timestamp"]
        for field in ("velocity", "orientation", "angular", "linear_acceleration"):
            names.extend(
                field + "_" + axis for axis in ("xyzw" if field == "orientation" else "xyz")
            )
        columns = [header.index(name) for name in names]
        rows = np.loadtxt(source, delimiter=";", usecols=columns, dtype=np.float64)
    if (
        rows.ndim != 2
        or not np.isfinite(rows).all()
        or not (rows[:, :3] == np.floor(rows[:, :3])).all()
    ):
        raise ValueError("Invalid telemetry or timing columns")
    return rows


def load(path: Path, n: int, seen: set[bytes]) -> tuple[Stream, dict]:
    rows = read(path)
    groups = np.unique(rows[:, 0])
    if len(groups) != n or (np.diff(rows[:, 0]) < 0).any():
        raise ValueError("Missing or interleaved KIOS flights")
    # The same vehicle can reappear under a different flight ID. Drop all
    # copies of ambiguous seconds, even if a local group alone looks complete.
    seconds, counts = np.unique(rows[:, 2], return_counts=True)
    blocked = set(seconds[counts != 10].astype(int).tolist())
    parts = {}
    records = {}
    for number in groups:
        data = rows[rows[:, 0] == number]
        if (np.diff(data[:, 1]) != 1).any():
            raise ValueError("Missing sequence number")
        x = convert(data[:, 3:])
        name = f"kios-{int(number):02d}"
        slices = list(segments(data[:, 2], blocked))
        if not slices:
            raise ValueError("Empty KIOS flight")
        records[name] = dict(
            rows=len(data),
            start=int(data[:, 2].min()),
            resets=int((np.diff(data[:, 2]) < 0).sum()),
            gaps=int((np.diff(data[:, 2]) > 1).sum()),
            end=int(data[:, 2].max()),
            segments=len(slices),
            excluded=len(data) - sum(b - a for a, b in slices),
        )
        for a, b in slices:
            flight = nominal(x[a:b])
            ids = keys(flight)
            # motion_keys ignores constant windows. Check multiplicity before
            # updating the global set so duplicates inside one run also fail.
            velocity = (flight.series[:, :, :3] * 1000).round().int()
            moving = (velocity.amax(1) != velocity.amin(1)).any(1)
            if len(ids) != int(moving.sum()) or seen.intersection(ids):
                raise ValueError("Shared velocity window")
            seen.update(ids)
            parts[f"{name}/{a}"] = flight
    return join(parts), records


def cohort(root: Path) -> tuple[Stream, dict]:
    cfg = json.loads(SPEC.read_bytes())
    folder = root / "external/prospect19"
    for name, sha in cfg["files"].items():
        if digest(folder / name) != sha:
            raise ValueError("Unexpected KIOS record")
    prior = known_motion(root)
    count = len(prior)
    _, old = load(folder / "7643456.csv", 7, prior)
    group, records = load(folder / "13682870.csv", 20, prior)
    if max(r["end"] for r in old.values()) >= min(r["start"] for r in records.values()):
        raise ValueError("Calibration and evaluation clocks overlap")
    return group, dict(
        files=cfg["files"],
        known=count,
        overlap=0,
        calibration=old,
        flights=records,
        nominalHz=10,
        seconds=len(group.flights),
    )


def independent_pass(results: dict, flights: int, classes: int) -> bool:
    if flights != 20 or classes != 7:
        return False
    m = results["rollout"]
    for mode in ("fixed", "adaptive"):
        s = m[mode]
        if (
            s["n"] < 3000
            or s["changed"]["n"] < 300
            or s["climbs"] < 30
            or m["intervals"][mode][0] < 0.90
        ):
            return False
    return passes(dict(results, learned=m))
