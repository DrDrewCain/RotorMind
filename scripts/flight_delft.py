"""Causal, training-only motion windows from TU Delft ODA OptiTrack trials.

Source: https://doi.org/10.4121/14214236.v1 . OptiTrack positions use Y
as vertical. Quaternion components in the source CSV are x, y, z, w.
"""

from __future__ import annotations

from hashlib import sha256
import io
import json
from pathlib import Path
import zlib

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .dynamics_trial import Bank
from .recorded_eval import rotation_matrix
from .train_flight import directions
from .util_field import motion_keys

STEP = 50_000_000
WARMUP = 10 * STEP


def motion(rows: np.ndarray) -> Tensor:
    """Trailing 125 ms least-squares velocity, using only acquired measurements."""
    stamps = rows[:, 0].astype(np.int64)
    grid = np.arange(stamps[0] + WARMUP, stamps[-1] + 1, STEP)
    rot = rotation_matrix(torch.tensor(rows[:, [7, 4, 5, 6]], dtype=torch.float32))
    # Estimate body up once, from the initial half second of this segment.
    mount = normalize(rot[stamps <= grid[0], 1].mean(0), dim=0)
    stop = stamps.searchsorted(grid, side="right")
    start = stamps.searchsorted(grid - 125_000_000)
    if (stop - start < 5).any() or (grid - stamps[stop - 1] > 20_000_000).any():
        raise ValueError("Inconsistent measurement time")
    # Fit on the actual clock instead of assuming a uniform camera frame rate.
    idx = start[:, None] + np.arange((stop - start).max())
    mask = idx < stop[:, None]
    idx = np.where(mask, idx, start[:, None])
    dt = (stamps[idx] - grid[:, None]) * 1e-9
    dt = (dt - (dt * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True)) * mask
    slopes = dt / (dt**2).sum(1, keepdims=True)
    v = np.einsum("ij,ijk->ik", slopes, rows[idx, 1:4])
    up = rot @ mount
    # Smooth over the same trailing measurements as the position fit.
    axis = normalize((up[idx] * torch.from_numpy(mask)[:, :, None]).sum(1), dim=1)
    return torch.cat((torch.tensor(v, dtype=torch.float32), axis), 1)


def clips(rows: np.ndarray) -> list[Tensor]:
    if rows.ndim != 2 or rows.shape[1] != 8 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Missing tracking measurements")
    t = rows[:, 0]
    dt = np.diff(t) * 1e-9
    q = rows[:, 4:]
    norms = np.linalg.norm(q, axis=1)
    if (dt <= 0).any() or (t != np.floor(t)).any() or (abs(norms - 1) > 0.001).any():
        raise ValueError("Invalid timestamp or orientation")
    speed = np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1) / dt
    # q and -q represent the same rotation.
    dot = abs((q[:-1] * q[1:]).sum(1)) / (norms[:-1] * norms[1:])
    broken = (dt > 0.020) | (speed > 6) | (dot < np.cos(0.30))
    # Long repeated poses indicate loss of tracking. A hover still has sensor noise.
    fixed = (rows[1:, 1:] == rows[:-1, 1:]).all(1)
    boundary = np.flatnonzero(np.diff(np.r_[False, fixed, False]))
    for a, z in boundary.reshape(-1, 2):
        if t[z] - t[a] >= STEP:
            broken[a:z] = True
    parts = []
    for block in np.split(rows, np.flatnonzero(broken) + 1):
        if block[-1, 0] - block[0, 0] < WARMUP + 40 * STEP:
            continue
        h = motion(block)
        parts.append(h.unfold(0, 41, 1).transpose(1, 2))
    return parts


def summarize(x: Tensor) -> dict[str, int]:
    path = directions(x[:, 20:, :3].flatten(0, 1)).reshape(-1, 21)
    changed = path[:, 0] != path[:, -1]
    late = (path[:, :11] != path[:, -1:]).all(1)
    climb = path[:, -1] == 3
    return dict(
        rows=len(x),
        changes=int(changed.sum()),
        late=int(late.sum()),
        climbs=int(climb.sum()),
        starts=int((changed & climb).sum()),
        lateStarts=int((late & climb).sum()),
    )


def dataset(folder: Path, manifest: str, others: list[Bank]) -> tuple[Bank, dict]:
    payload = (folder / "selection.json").read_bytes()
    if sha256(payload).hexdigest() != manifest:
        raise ValueError("Unexpected indoor flight selection")
    roster = json.loads(payload)["roster"]
    if len(roster) != 192 or len({r["trial"] for r in roster}) != len(roster):
        raise ValueError("Unexpected training roster")
    parts = []
    ids = []
    receipts = {}
    seen = set()
    for record in roster:
        key = str(int(record["trial"]))
        raw = (folder / "oda" / (key + ".csv")).read_bytes()
        signature = sha256(raw).hexdigest()
        if len(raw) != record["size"] or zlib.crc32(raw) != record["crc"] or signature in seen:
            raise ValueError("Wrong or duplicate tracking record")
        seen.add(signature)
        rows = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)
        groups = clips(rows)
        for i, group in enumerate(groups):
            parts.append(group)
            ids.extend([f"oda-{key}/{i}"] * len(group))
        receipts[key] = dict(
            sha=signature, frames=len(rows), segments=len(groups), windows=sum(map(len, groups))
        )
    bank = Bank(torch.cat(parts), torch.empty(0), ids)
    moving = motion_keys(bank)
    if (
        not moving
        or len(moving) != len(ids)
        or any(moving & motion_keys(b) or set(ids) & set(b.flights) for b in others)
    ):
        raise ValueError("Overlapping or stationary flight windows")
    return bank, dict(
        source=json.loads(payload)["source"],
        files=receipts,
        clock50ms=summarize(bank.series),
        clock1s=summarize(torch.cat([x[::20] for x in parts])),
        segments=len(parts),
    )
