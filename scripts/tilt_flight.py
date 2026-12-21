"""Causal orientation and velocity histories in the simulator's east/up/south axes."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .axis_flight import OFFSETS, AxisForecast
from .recorded_eval import rotation_matrix
from .sequence_flight import Batch, SequenceReadout, Window
from .stereo_flight import AXES

ARMS = ("velocity", "tilt")
LAGS = [0, 1, 2, 5, 10, 20]
STEPS = 21


def calibrate(tracks: list[tuple[Tensor, Tensor]]) -> Tensor:
    """Estimate the mounting direction at rest, weighting training flights equally."""
    axes = []
    for velocity, attitude in tracks:
        quiet = velocity.norm(dim=1) < 0.08
        if not quiet.any():
            raise ValueError("No low-speed orientation calibration")
        # Pull world vertical into the local frame by the transpose rotation.
        axis = attitude[quiet, 2].mean(0)
        if not axis.isfinite().all() or axis.norm() < 0.9:
            raise ValueError("Unstable calibration")
        axes.append(normalize(axis, dim=0))
    return normalize(torch.stack(axes).mean(0), dim=0)


def px4_normal(times: np.ndarray, q: np.ndarray, grid: np.ndarray) -> tuple[Tensor, Tensor]:
    """Look back only. Body FRD -z is up. Map the NED result to east/up/south."""
    if (
        times.dtype != np.int64
        or times.ndim != 1
        or not len(times)
        or np.any(np.diff(times) <= 0)
        or q.shape != (len(times), 4)
        or grid.dtype != np.int64
    ):
        raise ValueError("Invalid PX4 orientation clock")
    idx = times.searchsorted(grid, side="right") - 1
    fresh = torch.from_numpy((idx >= 0) & (grid - times[idx.clip(min=0)] <= 100000))
    n = -rotation_matrix(torch.as_tensor(q, dtype=torch.float32))[:, :, 2]
    up = n[:, [1, 2, 0]] * n.new_tensor([1, -1, -1])
    return up[idx.clip(min=0)].masked_fill(~fresh[..., None], 0), fresh


def window(v: Tensor, ticks: Tensor, up: Tensor, fresh: Tensor) -> Window:
    """Stack two aligned blocks, orientation followed by velocity so the last row is current v."""
    if (
        ticks.min() < 200
        or ticks.max() + 200 >= len(v)
        or not v.isfinite().all()
        or not up.isfinite().all()
        or up.shape != (len(ticks), STEPS, 3)
        or fresh.shape != up.shape[:2]
    ):
        raise ValueError("Incomplete history or outcome")
    h = v[ticks[:, None] + torch.arange(-20, 1) * 10]
    y = v[ticks[:, None] + torch.arange(1, 5) * 50]
    return torch.cat((up, h), 1), torch.cat((fresh, torch.ones_like(fresh)), 1), y


def regular(v: Tensor, attitude: Tensor, axis: Tensor, stride: int) -> Window:
    ticks = torch.arange(200, len(v) - 200, stride)
    n = attitude @ axis
    up = n[:, [0, 2, 1]] * v.new_tensor([1, 1, -1])
    idx = ticks[:, None] + torch.arange(-20, 1) * 10
    return window(v, ticks, up[idx], torch.ones_like(idx, dtype=torch.bool))


@torch.no_grad()
def prepare(windows: list[Window], net: AxisForecast) -> Batch:
    h, mask, y = [torch.cat(t) for t in zip(*windows, strict=True)]
    logits = torch.cat([net(b[:, [2 * STEPS - 1 + i for i in OFFSETS]], 4) for b in h.split(256)])
    return Batch(h, mask, y, logits)


class TiltReadout(SequenceReadout):
    """Share the velocity experts, optimization, outcome loss and adaptation across both arms."""

    def __init__(self, tilt: bool, *, extra_width: int = 0) -> None:
        super().__init__(False, width=len(LAGS) * 10 + 2 + extra_width)
        self.tilt = tilt

    def inputs(self, history: Tensor, valid: Tensor) -> Tensor:
        idx = [STEPS - 1 - i for i in LAGS]
        v = history[:, STEPS:][:, idx]
        ok = valid[:, idx] & self.tilt
        n = history[:, idx]
        a = ((n - v.new_tensor([0, 1, 0])) * 9.81).masked_fill(~ok[..., None], 0)
        # Project onto all candidate directions, retaining the margin to the fastest axis.
        axes = v.new_tensor(AXES).T
        speed = v @ axes
        gap = speed - v.abs().amax(2, keepdim=True)
        gap[:, :, 0] += 0.25
        seconds = v.new_tensor(LAGS).clamp_min(1)[None, :, None] / 20
        dv = (speed[:, :1] - speed) / seconds
        force = a @ axes
        change = (force[:, :1] - force).masked_fill(~(ok[:, :1] & ok)[..., None], 0)
        projected = v + 0.25 * a
        projected_gap = projected @ axes - projected.abs().amax(2, keepdim=True)
        projected_gap[:, :, 0] += 0.25
        shared = torch.cat([v.norm(dim=2), v[:, :, 1], a.norm(dim=2), ok.float()], 1)
        kinds = v.new_tensor([[1, 0], [0, 0], [0, 0], [0, 1], [0, -1], [0, 0], [0, 0]])
        local = torch.cat([speed, gap, dv, force, change, projected_gap], 1).transpose(1, 2)
        return torch.cat(
            [
                local.asinh(),
                shared.asinh()[:, None].expand(-1, 7, -1),
                kinds.expand(len(v), -1, -1),
            ],
            2,
        )
