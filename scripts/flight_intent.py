"""Infer a requested velocity change using only recent measured motion."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .flight_context import Context
from .flight_update import segments
from .instrument_motion import AXES


def goal_errors(t: np.ndarray, s: np.ndarray, anchors: np.ndarray, v: Tensor) -> Tensor:
    """Training and scoring targets only. Missing triplets remain missing."""
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or anchors.ndim != 1
        or anchors.dtype != np.int64
        or (np.diff(t) <= 0).any()
        or (np.diff(anchors) <= 0).any()
        or s.shape != (len(t), 11)
        or v.shape != (len(anchors), 3)
        or not v.isfinite().all()
    ):
        raise ValueError("Invalid reference or measurement clock")
    y = torch.full_like(v, torch.nan)
    if len(t):
        ids = t.searchsorted(anchors, side="right") - 1
        xyz = s[ids, 3:6]
        ok = (ids >= 0) & (anchors - t[ids] < 250000) & np.isfinite(xyz).all(1)
        # PX4 north/east/down to east/up/south.
        ref = torch.as_tensor(xyz[ok][:, [1, 2, 0]], dtype=v.dtype, device=v.device)
        y[ok] = ref * v.new_tensor([1, -1, -1]) - v[ok]
    return y


def shifted(y: Tensor, flights: list[str]) -> Tensor:
    """Break time alignment inside each flight, preserving the availability mask."""
    if y.shape != (len(flights), 3):
        raise ValueError("Missing flight assignments")
    x = y.clone()
    for i, j in segments(flights):
        idx = i + torch.where(torch.isfinite(y[i:j]).all(1))[0]
        x[idx] = y[idx].roll(len(idx) // 2, 0)
    return x


def masked_loss(estimate: Tensor, y: Tensor) -> Tensor:
    if estimate.shape != y.shape or estimate.size(-1) != 3:
        raise ValueError("Expected a velocity vector per decision")
    mask = y.isfinite().all(-1)
    return F.smooth_l1_loss(estimate[mask], y[mask].asinh(), beta=0.2, reduction="sum") / (
        3 * mask.sum().clamp_min(1)
    )


class Intent(Context):
    """The same three estimated components feed both the auxiliary and direction losses."""

    def __init__(self) -> None:
        super().__init__()
        self.request = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))
        self.effect = nn.Linear(1, 4, bias=False)
        nn.init.zeros_(self.effect.weight)

    def residual(self, z: Tensor) -> Tensor:
        signed: Tensor = self.request(z[:, 1:]).reshape(len(z), 3, 2)
        return (signed[:, :, 0] - signed[:, :, 1]) * 0.5

    def estimate(self, x: Tensor, expert: Tensor) -> Tensor:
        return self.residual(self.representation(x, expert)).sinh()

    def outputs(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        z = self.representation(x, expert)
        delta = self.residual(z)
        logits, q, k = self.readout(z).split([4, 16, 16], dim=2)
        logits = logits + self.effect((delta @ AXES.to(delta).T).unsqueeze(2))
        return logits.transpose(1, 2), F.normalize(q, dim=2), F.normalize(k, dim=2), delta

    def forward(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, q, k, _ = self.outputs(x, expert)
        return logits, q, k
