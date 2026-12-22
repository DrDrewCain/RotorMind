"""DronePropA, Ismail et al. (2024), doi:10.17632/ftdyxrr3c5.1, CC BY 4.0.

Supply all 40 F0 .mat files under external/dronepropa/. Table 1 of the
data article identifies rows 1 and 22-24 of commander_data as time and
measured position. Optional .npy caches are those four columns in float64.
Only those measured fields are retained. No reference trajectory or commands.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor

BANK = "abef1e14a11c92c8430548bcfa943f0728c664b965631eb29556e40c1fda77c6"


def read(folder: Path, name: str) -> np.ndarray:
    cache = folder / (name + ".npy")
    if cache.is_file():
        return np.asarray(np.load(cache, allow_pickle=False), dtype="<f8")
    from scipy.io import loadmat

    raw = loadmat(folder / (name + ".mat"), variable_names=["commander_data"])["commander_data"]
    if raw.ndim != 2 or raw.shape[0] != 37:
        raise ValueError("Expected 37 commander rows")
    return np.asarray(raw[[0, 21, 22, 23]].T, dtype="<f8")


def measured(a: np.ndarray) -> tuple[Tensor, dict]:
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Need finite time and XYZ measurements")
    us = np.rint((a[:, 0] - a[0, 0]) * 1e6).astype(np.int64)
    dt = np.diff(us)
    if dt.min() <= 0 or dt.max() > 50000:
        raise ValueError("Repeated time or missing data in a flight")
    ticks = np.arange(0, us[-1] + 1, 50000)
    if len(ticks) < 47:
        raise ValueError("Not enough valid time")
    idx = np.searchsorted(us, ticks, side="right") - 1
    i, j = idx[6:], idx[3:-3]
    xyz = a[:, [1, 3, 2]] * np.array([1.0, 1.0, -1.0])
    v = (xyz[i] - xyz[j]) * 1e6 / (us[i] - us[j])[:, None]
    return torch.tensor(np.c_[xyz[i], v], dtype=torch.float32), dict(
        raw=len(a),
        missing_ms=int((dt - 1000).clip(0).sum() // 1000),
        max_delay_us=int((ticks - us[idx]).max()),
        samples=len(i),
    )


def check_overlap(train: list[Tensor], test: list[Tensor]) -> None:
    """Compare each moving five-second window against the opposite split."""
    seen: set[bytes] = set()
    for group in (train, test):
        current: set[bytes] = set()
        for rows in group:
            xyz = rows[:, :3].contiguous().numpy()
            moving = np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 0.001
            steps = np.r_[0, np.cumsum(moving)]
            for i in np.flatnonzero(steps[99:] > steps[:-99]):
                current.add(sha256(xyz[i : i + 100].tobytes()).digest())
        if current & seen:
            raise ValueError("Shared motion window")
        seen = current


def corpus(folder: Path) -> tuple[dict[str, Tensor], dict[str, Tensor], dict]:
    files = sorted({p.stem for p in folder.glob("F0*") if p.suffix in (".mat", ".npy")})
    if len(files) != 40:
        raise ValueError("Expected all 40 healthy flights")
    train: dict[str, Tensor] = {}
    test: dict[str, Tensor] = {}
    hashes = {}
    positions = set()
    receipt = {}
    for k in files:
        a = read(folder, k)
        hashes[k] = sha256(a.tobytes()).hexdigest()
        positions.add(sha256(a[:, 1:].tobytes()).hexdigest())
        group = train if "_D1_" in k else test
        group[k], receipt[k] = measured(a)
    if (
        len(train) != 30
        or len(positions) != 40
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BANK
    ):
        raise ValueError("Unknown or repeated DronePropA files")
    check_overlap(list(train.values()), list(test.values()))
    return train, test, dict(hashes=hashes, logs=receipt, train=sorted(train), test=sorted(test))
