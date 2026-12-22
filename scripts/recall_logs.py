"""Prepare regular 20 Hz motion histories for one-second recall experiments.

Additional evaluation only:
RCL-NUS/NeuroMHE c26a44813acc0bb8a00f696bebe1ff5168a00586, SecVII-C real
experiment vehicle_local_position_0.csv files named after their parent
directory (spaces to underscores), and the single ETH/UZH RPG Blackbird
clover example in uzh-rpg/learned_inertial_model_odometry at
d0d420f035493c73812c27f94f80e4765477f8f9 named after split. No imagery.
"""

from __future__ import annotations
import csv
import io
import json
from hashlib import sha256
from pathlib import Path
from typing import Iterator
import numpy as np
import torch
from torch import Tensor

from .diagnose_recorded import read
from .forecast_transfer import read_flight
from .pilot_transfer import unseen
from .recorded_eval import EUROC, TRAIN, TEST, VALIDATION
from .recorded_words import digest
from .train_flight import directions

NUS = "8bd95c3af69727e242f6b12e4ff7a06f35b826c8d8eed20eea9482ef45750a33"
CLOVER = {
    "test": "2964c63e5f37a2db52707b25057a1b941f2885e153d3327768d3b8c1f5503ee1",
    "val": "27ff7bf6fa3169a2c1f52fb02e2a399bcbb6069ac3017beda2949aa2f0d02e7f",
    "train": "7df533a8ea854fa9963ad0162206702d9943a3d71f43ce15109cc4d6dccd26fc",
}


def px4(raw: bytes) -> tuple[list[Tensor], dict]:
    """Retain only contiguous valid PX4 measurements, using trailing fixes."""
    data = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    stamps = np.array([int(r["timestamp"]) for r in data], dtype=np.int64)
    if not len(stamps) or (np.diff(stamps) <= 0).any():
        raise ValueError("Unordered flight")
    flags = ["xy_valid", "z_valid", "v_xy_valid", "v_z_valid"]
    resets = ["xy_reset_counter", "z_reset_counter", "vxy_reset_counter", "vz_reset_counter"]
    ok = np.array([all(int(r[k]) == 1 for k in flags) for r in data])
    counts = np.array([[int(r[k]) for k in resets] for r in data])
    cuts = (
        (np.diff(stamps) > 100000)
        | np.any(np.diff(counts, axis=0) != 0, axis=1)
        | ~ok[1:]
        | ~ok[:-1]
    )
    out = []
    short = 0
    for ids in np.split(np.arange(len(stamps)), np.flatnonzero(cuts) + 1):
        if not ok[ids[0]]:
            continue
        t = stamps[ids] - stamps[ids[0]]
        if t[-1] < 2000000:
            short += len(ids)
            continue
        ticks = np.arange(0, t[-1] + 1, 50000)
        idx = np.searchsorted(t, ticks, side="right") - 1
        rows = [[float(data[i][k]) for k in ("y", "z", "x", "vy", "vz", "vx")] for i in ids[idx]]
        sample = torch.tensor(rows, dtype=torch.float32) * torch.tensor([1, -1, -1, 1, -1, -1])
        if not sample.isfinite().all() or (t[idx] > ticks).any():
            raise ValueError("Invalid PX4 sample")
        out.append(sample)
    return out, dict(samples=len(data), invalid=int((~ok).sum()), short=short, segments=len(out))


def from_positions(xyz: np.ndarray, clock: np.ndarray, step: int, start: int) -> Tensor:
    """Use a trailing 150 ms finite difference. Preserve the Zurich clock phase."""
    if (np.diff(clock) <= 0).any() or not np.isfinite(clock).all() or not np.isfinite(xyz).all():
        raise ValueError("Invalid position log")
    ids = np.arange(start, len(clock), step)
    prev = ids - 3 * step
    if prev.min() < 0:
        raise ValueError("Insufficient velocity history")
    vel = (xyz[ids] - xyz[prev]) / (clock[ids] - clock[prev])[:, None]
    return torch.tensor(np.c_[xyz[ids], vel], dtype=torch.float32)


def clover(folder: Path) -> Tensor:
    import h5py

    times = []
    positions = []
    for name, expected in CLOVER.items():
        path = folder / (name + ".hdf5")
        if digest(path) != expected:
            raise ValueError("Changed Blackbird recording")
        with h5py.File(path, "r") as source:
            times.append(source["ts"][:])
            positions.append(source["traj_target"][:, :3])
    t = np.concatenate(times)
    p = np.concatenate(positions)[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    if len(t) != 15100 or not np.allclose(np.diff(t), 0.01, atol=1e-5):
        raise ValueError("Expected one continuous Blackbird flight")
    return from_positions(p, t, 5, 30)


def pilots(folder: Path, known: dict[str, str]) -> Iterator[Tensor]:
    names = sorted(k for k in known if k.startswith("piloted/"))
    files = sorted(folder.glob("*_500hz_freq_sync.csv"))
    if len(names) != 18 or ["piloted/" + p.name for p in files] != names:
        raise ValueError("Missing pilots")
    for k, p in zip(names, files, strict=True):
        if digest(p) != known[k]:
            raise ValueError("Unrecognized pilot recording")
        v = read_flight(p)
        yield torch.cat([(v.double().cumsum(0) / 200).float(), v], 1)[::10]


def training(root: Path, known: dict[str, str]) -> tuple[list[list[Tensor]], list[Tensor]]:
    train = [euroc(root, known, k) for k in TRAIN]
    return [train, list(pilots(root / "external/piloted", known))], [
        euroc(root, known, k) for k in VALIDATION
    ]


def euroc(root: Path, known: dict[str, str], name: str) -> Tensor:
    track = read((root / "euroc" / (name + ".csv")).read_bytes())
    if name not in EUROC or track.digest != known[name]:
        raise ValueError("Unrecognized EuRoC source")
    return torch.cat([track.position, track.velocity], 1)[::10]


def held(root: Path, known: dict[str, str]) -> tuple[dict[str, dict[str, Tensor]], dict]:
    bank = set(known.values())
    local = root / "external"
    tracks, zh = unseen(local / "uzh-tracks", bank)
    zurich = {}
    for k, _, r in tracks:
        x = np.loadtxt(local / "uzh-tracks" / (k + ".txt"), skiprows=1)
        xyz = x[:, [1, 3, 2]] * np.array([1.0, 1.0, -1.0])
        out = from_positions(xyz, x[:, 0], 25, 150)
        if not torch.equal(directions(out[::20, 3:]), directions(r[:, 3:6])):
            raise ValueError("Changed Zurich targets")
        zurich[k] = out
    files = {p.stem: p for p in (local / "nus-real").glob("*.csv")}
    hashes = {k: digest(p) for k, p in files.items()}
    if len(files) != 11 or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != NUS:
        raise ValueError("Unexpected NUS file bank")
    all_hashes = [*known.values(), *zh.values(), *hashes.values(), *CLOVER.values()]
    if len(all_hashes) != len(set(all_hashes)):
        raise ValueError("Overlapping flight files")
    logs = {}
    manifest = {}
    for name, p in sorted(files.items()):
        blocks, manifest[name] = px4(p.read_bytes())
        for i, b in enumerate(blocks):
            logs[f"{name}/{i}"] = b
    sets = {
        "euroc": {k: euroc(root, known, k) for k in TEST},
        "zurich": zurich,
        "nus": logs,
        "blackbird": {"clover": clover(local / "blackbird-clover")},
    }
    return sets, dict(nus=hashes, nus_details=manifest, blackbird=CLOVER, zurich=zh, original=known)
