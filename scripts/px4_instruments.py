"""Training-only inertial transfer from PX4Forecast v1.1.3 (see px4_trial for attribution)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .dynamics_trial import Bank
from .inertial_stream import Stream, Windows, windows
from .px4_trial import CHECKSUM, audit, verify_windows
from .recorded_eval import rotation_matrix
from .util_field import motion_keys


def align_training(data: Mapping[str, np.ndarray], grid: np.ndarray) -> tuple[Tensor, np.ndarray]:
    """Use the last observed value only. Invalid ticks disqualify the entire training window."""
    if grid.ndim != 1 or len(grid) < 401 or (np.diff(grid) != 5000).any():
        raise ValueError("Expected a 200 Hz PX4 clock")
    valid = np.ones(len(grid), dtype=bool)

    def latest(name: str) -> np.ndarray:
        t = data[name + "_timestamp_us"]
        if t.ndim != 1 or not len(t) or (np.diff(t) <= 0).any():
            raise ValueError("Invalid PX4 timestamps")
        index = t.searchsorted(grid, side="right") - 1
        valid[:] &= (index >= 0) & (grid - t[index] <= 100000)
        return index.clip(min=0)

    def take(name: str, dim: int = 3) -> Tensor:
        ids = latest(name)
        value = data[name + "_value"]
        if value.shape != (len(data[name + "_timestamp_us"]), dim):
            raise ValueError("Invalid instrument dimensions")
        x = value[ids]
        valid[:] &= np.isfinite(x).all(1)
        return torch.from_numpy(x).float()

    qid = latest("local_quality")
    for key in ("v_xy_valid", "v_z_valid"):
        valid &= data["local_quality_" + key][qid] == 1
    for key in ("vxy_reset_counter", "vz_reset_counter"):
        valid[1:] &= np.diff(data["local_quality_" + key][qid]) == 0
    v, omega, acc = take("velocity"), take("angular_velocity"), take("acceleration")
    q = take("attitude", 4)
    valid &= (q.norm(dim=1) - 1).abs().numpy() <= 0.001
    q[~valid] = q.new_tensor([1.0, 0.0, 0.0, 0.0])
    rot = rotation_matrix(q)
    gyro = (rot @ omega.unsqueeze(2)).squeeze(2)
    # Training traces show near -g on axis 3 at rest. Test the body specific
    # force interpretation, distinct from the release's documented NED label.
    linear = (rot @ acc.unsqueeze(2)).squeeze(2) + v.new_tensor([0, 0, 9.81])
    ned = torch.stack([v, -rot[:, :, 2], gyro, linear], 1)
    x = (ned[:, :, [1, 2, 0]] * ned.new_tensor([1, -1, -1])).flatten(1)
    x[~valid] = 0
    return x, valid


def complete_windows(x: Tensor, valid: np.ndarray) -> Windows:
    if valid.shape != (len(x),) or valid.dtype != np.bool_:
        raise ValueError("Expected matching validity mask")
    keep = torch.from_numpy(valid).unfold(0, 401, 20).all(1)
    w = windows(x, x.new_zeros((len(x), 2)), 10)
    return Windows(*(a[::2][keep] for a in w))


def keys(w: Windows) -> set[bytes]:
    return motion_keys(Bank(w.series, torch.empty(0), []))


def bank(root: Path, streams: dict[str, Stream]) -> tuple[Windows, dict]:
    folder = root / "external/px4forecast"
    groups = audit(folder)
    verify_windows(root, groups)
    used = set().union(*(keys(g.data) for g in streams.values()))
    receipts = {}
    chunks = []
    for name, ticks in groups["train"].items():
        with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as log:
            if not len(log["acceleration_timestamp_us"]):
                receipts[name] = dict(n=0, missing="acceleration")
                continue
            grid = np.arange(ticks[0] - 1000000, ticks[-1] + 1000001, 5000)
            x, ok = align_training(log, grid)
        part = complete_windows(x, ok)
        ids = keys(part)
        if used.intersection(ids):
            raise ValueError("Duplicate training trajectory")
        used.update(ids)
        receipts[name] = dict(
            n=len(part.series), valid=int(ok.sum()), total=len(ok), distinct=len(ids)
        )
        if len(part.series):
            chunks.append(part)
    if not chunks:
        raise ValueError("No complete PX4 training windows")
    return Windows(*(torch.cat(t) for t in zip(*chunks, strict=True))), dict(
        catalog=CHECKSUM, records=receipts, overlap=0
    )
