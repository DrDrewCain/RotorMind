"""Load held-out MILUV ifo001 CSV pairs from external/miluv13/<archive stem>/.

Extract only the mocap.csv and imu_px4.csv members from the listed archives.
Their SHA-256s and source URLs are in configs/replay/miluv-transfer.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from torch import Tensor
from .dynamics_trial import Bank, data
from .inertial_stream import (
    FRESH,
    HZ,
    Stream,
    Windows,
    collect,
    join,
    physical,
    rotate,
    segments,
    windows,
)
from .recorded_eval import rotation_matrix
from .recorded_words import digest
from .util_field import motion_keys

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/miluv-transfer.json"
DELAY = 100_000_000
STEP = 1_000_000_000 // HZ


def family(name: str) -> str:
    if "_remoteControl" in name:
        return "piloted"
    return "random" if "_random" in name else "structured"


def ordered(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid telemetry")
    ns = np.rint(1e9 * x[:, 0]).astype(np.int64)
    keep = np.r_[True, np.diff(np.maximum.accumulate(ns)) > 0]
    return ns[keep], x[keep, 1:]


def align_streams(pose: np.ndarray, imu: np.ndarray) -> tuple[Tensor, np.ndarray]:
    t, p = ordered(pose)
    u, s = ordered(imu)
    if (
        p.shape[1] != 7
        or s.shape[1] != 6
        or not np.allclose(np.linalg.norm(p[:, 3:], axis=1), 1, atol=0.01)
    ):
        raise ValueError("Unexpected pose or IMU")
    grid = np.arange(max(t[0] + DELAY, u[0]), min(t[-1], u[-1]) + 1, STEP, dtype=np.int64)
    ok = np.ones(len(grid), dtype=np.bool_)

    def index(stamps: np.ndarray, when: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(stamps, when, side="right") - 1
        ok[when - stamps[idx] > FRESH] = False
        return idx

    current = index(t, grid)
    prior = index(t, grid - DELAY)
    sensor = index(u, grid)
    dt = t[current] - t[prior]
    ok[dt <= 0] = False
    v = (p[current, :3] - p[prior, :3]) * (1e9 / dt.clip(min=1)[:, None])
    q = torch.tensor(p[current][:, [6, 3, 4, 5]], dtype=torch.float32)
    x = physical(
        rotate(torch.tensor(v, dtype=torch.float32)),
        rotation_matrix(q),
        torch.tensor(s[sensor], dtype=torch.float32),
        q.new_tensor([0.0, 0.0, 1.0]),
    )
    return x, ok


def known_motion(root: Path) -> set[bytes]:
    prior = set().union(*(motion_keys(b) for split in data(root) for b in split))
    groups, _ = collect(root)
    for g in groups.values():
        prior.update(motion_keys(Bank(g.data.series, torch.empty(0), [])))
    return prior


def validate(records: dict, prior: set[bytes]) -> None:
    if len(records) != 17 or set(map(family, records)) != {"piloted", "random", "structured"}:
        raise ValueError("Missing flight or family")
    for k in ("mocap.csv", "imu_px4.csv", "archive"):
        if len({v[k] for v in records.values()}) != len(records):
            raise ValueError("Repeated telemetry source")
    if not prior:
        raise ValueError("Missing overlap reference")


def cohort(root: Path) -> tuple[dict[str, Stream], dict]:
    spec = json.loads(SPEC.read_bytes())
    records = spec["records"]
    prior = known_motion(root)
    validate(records, prior)
    parts, audit = read_flights(root / "external/miluv13", records, prior, set())
    streams = {k: join({n: w for n, w in parts.items() if family(n) == k}) for k in spec["groups"]}
    streams["all"] = join(parts)
    return streams, audit


def read_flights(
    directory: Path, records: dict, prior: set[bytes], normalized: set[bytes]
) -> tuple[dict[str, Windows], dict]:
    appeared: set[bytes] = set()

    audit = {}
    parts = {}
    for name, meta in records.items():
        folder = directory / name

        def read(key: str) -> np.ndarray:
            path = folder / key
            if digest(path) != meta[key]:
                raise ValueError("Changed MILUV telemetry")
            return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)

        pose, imu = read("mocap.csv"), read("imu_px4.csv")
        h = sha256(np.rint((pose[:, 1:4] - pose[0, 1:4]) * 1000).astype("<i8").tobytes()).digest()
        x, ok = align_streams(pose, imu)
        flights = {
            f"{name}/{a}": windows(x[a:b], torch.zeros(b - a, 2), HZ) for a, b in segments(ok)
        }
        keys = motion_keys(Bank(join(flights).data.series, torch.empty(0), []))
        if (
            h in normalized
            or not keys
            or not keys.isdisjoint(prior)
            or not keys.isdisjoint(appeared)
        ):
            raise ValueError("Duplicate, constant or overlapping trajectory")
        normalized.add(h)
        appeared.update(keys)
        parts.update(flights)
        audit[name] = dict(
            family=family(name),
            total=len(ok),
            valid=int(ok.sum()),
            segments=len(flights),
            n=sum(len(w.series) for w in flights.values()),
            distinct=len(keys),
            latePose=len(pose) - len(ordered(pose)[0]),
            lateImu=len(imu) - len(ordered(imu)[0]),
            trajectory=h.hex(),
        )
    return parts, dict(records=audit, prior=len(prior), distinct=len(appeared), overlap=0)
