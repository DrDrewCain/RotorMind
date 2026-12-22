"""Align physical instruments to measured velocity without filling future gaps."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple
import json

import numpy as np
import torch
from torch import Tensor
from .aiio_field import RELEASE, latest, members
from .dynamics_trial import Bank
from .inertial_replay import HZ, align, audit
from .recorded_eval import TRAIN, VALIDATION, TEST, rotation_matrix
from .recorded_words import digest
from .tilt_flight import calibrate
from .tilt_trial import euroc
from .util_field import motion_keys

CATALOG = "6407bccaf140d38ab1d5a8ce3f468095c93e6fe1501a97c2547510a17d22fa67"
FRESH = 75_000_000


class Windows(NamedTuple):
    series: Tensor
    sensor: Tensor
    rpm: Tensor


def segments(ok: np.ndarray) -> Iterator[tuple[int, int]]:
    if ok.ndim != 1 or ok.dtype != np.bool_:
        raise ValueError("Expected a one-dimensional validity mask")
    for a, b in np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2):
        if b - a >= 2 * HZ + 1:
            yield int(a), int(b)


def arrivals(index: np.ndarray) -> Tensor:
    """Whether the latest available sample changed, without exposing absolute time."""
    if index.ndim != 1 or not len(index):
        raise ValueError("Missing instrument indices")
    return torch.from_numpy(np.r_[False, index[1:] != index[:-1]]).float().unsqueeze(1)


def summarize(frames: Tensor) -> Tensor:
    if frames.ndim != 4 or frames.shape[1:3] != (20, 10) or frames.size(-1) not in (6, 8):
        raise ValueError("Invalid sensor frame")
    imu = frames[:, :, :, :6].contiguous()
    bins = torch.cat([imu.mean(2), imu.std(2, unbiased=False)], 2)
    if frames.size(-1) == 8:
        return torch.cat([bins, frames.flatten(2)], 2)
    return bins


def windows(x: Tensor, rpm: Tensor, stride: int) -> Windows:
    if (
        x.shape not in ((len(x), 12), (len(x), 14), (len(x), 15))
        or len(x) <= 2 * HZ
        or rpm.shape != (len(x), 2)
        or stride not in (10, HZ)
    ):
        raise ValueError("Expected complete 200 Hz windows")
    issue = torch.arange(HZ, len(x) - HZ, stride)
    series = x[issue[:, None] + torch.arange(-HZ, HZ + 1, 10), :6]
    size = 8 if x.size(1) == 14 else 6
    frames = x[issue[:, None] + torch.arange(1 - HZ, 1), 6 : 6 + size].reshape(-1, 20, 10, size)
    instrument = summarize(frames)
    if x.size(1) == 15:
        ends = issue[:, None] + torch.arange(10 - HZ, 1, 10)
        instrument = torch.cat([instrument, x[ends, 12:]], 2)
    motor = rpm[issue[:, None] + torch.arange(0, HZ + 1, 50)]
    return Windows(series, instrument, motor)


def rotate(x: Tensor) -> Tensor:
    return x[:, [0, 2, 1]] * x.new_tensor([1, 1, -1])


def physical(v: Tensor, r: Tensor, imu: Tensor, axis: Tensor) -> Tensor:
    """Express gyro and linear acceleration in the same east/up/south axes as v."""
    if imu.shape != (len(v), 6) or r.shape != (len(v), 3, 3):
        raise ValueError("Missing inertial measurements")
    up = rotate(r @ axis)
    gyro = rotate((r @ imu[:, :3, None]).squeeze(2))
    force = rotate((r @ imu[:, 3:, None]).squeeze(2))
    force[:, 1] -= 9.81
    return torch.cat([v, up, gyro, force], 1)


def body_axis(r: Tensor, up: Tensor, index: int) -> Tensor:
    """Use an orthogonal body reference without assuming it points along travel."""
    if (
        r.shape != (len(r), 3, 3)
        or up.shape != (3,)
        or not torch.isclose(up.norm(), up.new_tensor(1.0))
        or index not in range(3)
    ):
        raise ValueError("Invalid attitude frame")
    axis = torch.eye(3, dtype=up.dtype, device=up.device)[index] - up[index] * up
    if axis.norm() < 0.1:
        raise ValueError("Reference axis nearly parallel to up")
    return rotate(r @ (axis / axis.norm()))


def aligned(
    a: dict[str, np.ndarray], *, attitude: bool = False, detailed: bool = False
) -> tuple[Tensor, Tensor, np.ndarray]:
    start, end = a["imu_clock"][0].min(), a["imu_clock"][0].max()
    grid = np.arange(start, end + 1, 5_000_000, dtype=np.int64)
    indices = {}
    flags = {}
    for key in ["odom", "imu", "rpm"]:
        log, stamp = a[key + "_clock"]
        indices[key], flags[key] = latest(log, stamp, grid, FRESH)
    ok = flags["odom"] & flags["imu"]
    o = torch.from_numpy(a["odom"][indices["odom"]])
    imu = torch.from_numpy(a["imu"][indices["imu"]])
    r = rotation_matrix(o[:, 3:])
    x = physical(rotate(o[:, :3]), r, imu, o.new_tensor([0.0, 0.0, 1.0]))
    if attitude:
        x = torch.cat([x, body_axis(r, o.new_tensor([0.0, 0.0, 1.0]), 0)], 1)
    if detailed:
        if attitude:
            raise ValueError("Select a single sensor extension")
        x = torch.cat([x, arrivals(indices["imu"]).expand(-1, 2)], 1)
    rpm = torch.from_numpy(a["rpm"][indices["rpm"]])
    effort = (rpm / 15000).square().mean(1)
    valid = torch.from_numpy(flags["rpm"])
    return x, torch.stack([effort.masked_fill(~valid, 0), valid.float()], 1), ok


class Stream(NamedTuple):
    data: Windows
    flights: list[str]


def join(parts: dict[str, Windows]) -> Stream:
    if not parts:
        raise ValueError("No usable segments")
    return Stream(
        Windows(*(torch.cat(t) for t in zip(*parts.values(), strict=True))),
        [name for name, w in parts.items() for _ in range(len(w.series))],
    )


def euroc_imu(root: Path, name: str, *, detailed: bool = False) -> Tensor:
    if name not in TRAIN + VALIDATION + TEST:
        raise ValueError("Unknown EuRoC track")
    imu = root / "external/eth-imu"
    t = np.loadtxt(
        root / "euroc" / (name + ".csv"), delimiter=",", skiprows=1, usecols=0, dtype=np.int64
    )
    path = imu / (name + ".csv")
    stamps = np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 7), dtype=np.float32)
    idx = align(t, stamps)
    a = torch.from_numpy(raw[idx])
    return torch.cat([a, arrivals(idx).expand(-1, 2)], 1) if detailed else a


def collect(
    root: Path, *, attitude: bool = False, detailed: bool = False
) -> tuple[dict[str, Stream], dict]:
    if detailed and attitude:
        raise ValueError("Select a single sensor extension")
    folder = root / "external/aiio11/raw"
    if digest(folder / "catalog.json") != CATALOG:
        raise ValueError("Unrecognized AI-IO catalog")
    index = json.loads((folder / "catalog.json").read_bytes())
    expected = members()
    if index["archive"] != RELEASE or len(index["records"]) != len(expected):
        raise ValueError("Incomplete input set")
    imu = root / "external/eth-imu"
    pins = audit(root / "euroc", imu)
    used: set[bytes] = set()
    receipts = {}
    groups: dict[str, dict[str, Windows]] = {
        k: {} for k in ["train", "dev", "euroc", "extra", "manual", "pattern"]
    }

    def register(key: str, role: str, parts: dict[str, Windows], valid: int, total: int) -> None:
        if not parts and role != "extra":
            raise ValueError("Empty held-out recording")
        if any(k.partition("/")[0] != key for k in parts) or key in receipts:
            raise ValueError("Duplicate ID")
        keys = set().union(
            *(motion_keys(Bank(t.series, torch.empty(0), [])) for t in parts.values())
        )
        if (parts and not keys) or used.intersection(keys):
            raise ValueError("Overlapping or constant flight")
        used.update(keys)
        groups[role].update(parts)
        receipts[key] = dict(
            group=role,
            total=total,
            valid=valid,
            segments=len(parts),
            distinct=len(keys),
            n=sum(len(w.series) for w in parts.values()),
        )

    tracks = euroc(root, TRAIN + VALIDATION + TEST)
    axis = calibrate([(tracks[k].velocity, tracks[k].attitude) for k in TRAIN])
    for name, track in tracks.items():
        signals = euroc_imu(root, name, detailed=detailed)
        x = physical(track.velocity, track.attitude, signals[:, :6], axis)
        if detailed:
            x = torch.cat([x, signals[:, 6:]], 1)
        if attitude:
            x = torch.cat([x, body_axis(track.attitude, axis, 2)], 1)
        role = "train" if name in TRAIN else "dev" if name in VALIDATION else "euroc"
        part = windows(x, torch.zeros(len(x), 2), 10 if role == "train" else HZ)
        register(name, role, {name: part}, len(x), len(x))

    for name, record in index["records"].items():
        role = record["role"]
        if expected.pop(record["file"]) != (name, role):
            raise ValueError("Role mismatch")
        f = folder / (name + ".npz")
        if digest(f) != record["sha256"]:
            raise ValueError("Changed AI-IO flight")
        with np.load(f, allow_pickle=False) as d:
            x, motor, ok = aligned({k: d[k] for k in d.files}, attitude=attitude, detailed=detailed)
        parts = {
            f"{name}/{start}": windows(
                x[start:end], motor[start:end], 10 if role == "train" else HZ
            )
            for start, end in segments(ok)
        }
        if role == "train":
            role = "extra"
        register(name, role, parts, int(ok.sum()), len(ok))
    streams = {k: join(v) for k, v in groups.items()}
    if [len(streams[k].flights) for k in ("train", "dev", "euroc")] != [13613, 200, 448]:
        raise ValueError("Changed EuRoC cohort")
    return streams, dict(eth=pins, aiio=CATALOG, flights=receipts, overlap=0, axis=axis.tolist())
