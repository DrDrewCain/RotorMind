"""Supervise a route-free motion model with observed tilt and PX4 collective requests.

The airframe proxies describe net motion. They are not calibrated motor forces.
All training references are isolated from the forecast path.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .flight_context import Context
from .instrument_motion import AXES

MODES = ("baseline", "tilt", "load")


def effort(t: np.ndarray, z: np.ndarray, anchors: np.ndarray) -> Tensor:
    """Change of requested collective from the preceding 250 ms, in 0.05 units."""
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or z.shape != t.shape
        or anchors.ndim != 1
        or anchors.dtype != np.int64
        or (np.diff(t) <= 0).any()
        or (np.diff(anchors) <= 0).any()
    ):
        raise ValueError("Invalid thrust stream")
    if not len(t):
        return torch.full((len(anchors), 4), torch.nan)
    query = anchors[:, None] + 50000 * np.arange(-4, 21)
    ids = t.searchsorted(query, side="right") - 1
    samples = z[ids]
    # Require a publication in each disjoint (query-50ms,query] bin.
    valid = (ids >= 0) & (query - t[ids] < 50000) & np.isfinite(samples) & (np.abs(samples) <= 1)
    q = np.where(valid, -samples, np.nan).reshape(len(anchors), 5, 5).mean(2)
    return torch.tensor((q[:, 1:] - q[:, :1]) * 20, dtype=torch.float32)


def targets(series: Tensor, thrust: Tensor | None = None) -> Tensor:
    """Quarter means relative to the last observed quarter, with no cross-flight fills."""
    if series.shape != (len(series), 41, 6):
        raise ValueError("Incomplete trajectory")
    s = series[:, 16:]
    u = s[:, :, 3:].reshape(-1, 5, 5, 3)
    ok = (u.norm(dim=3) - 1).abs().lt(0.01).all(2)
    up = u.mean(2)
    a = series[:, 15::5, :3].diff(dim=1) * 4
    axial = ((a + a.new_tensor([0, 9.81, 0])) * F.normalize(up, dim=2)).sum(2, keepdim=True)
    loads = torch.cat([up * 9.81, axial], 2).masked_fill(~ok[:, :, None], torch.nan)
    delta = loads[:, 1:] - loads[:, :1]
    if thrust is None:
        thrust = series.new_full((len(series), 4), torch.nan)
    if thrust.shape != (len(series), 4):
        raise ValueError("Expected four thrust changes")
    return torch.cat([delta, thrust[:, :, None]], 2)


def objective(pred: Tensor, y: Tensor, mode: str) -> Tensor:
    if pred.shape != (len(y), 4, 5) or pred.shape != y.shape or mode not in MODES:
        raise ValueError("Unknown supervision or bad labels")
    if mode == "baseline":
        return pred.new_zeros(())
    mask = y.isfinite()
    truth = y.masked_fill(~mask, 0).asinh()
    scores = F.smooth_l1_loss(pred, truth, beta=0.2, reduction="none") * mask
    base = scores[:, :, :4].sum() / mask[:, :, :4].sum().clamp_min(1)
    if mode == "tilt":
        return base
    return base + scores[:, :, 4].sum() / mask[:, :, 4].sum().clamp_min(1)


class Load(Context):
    """Predict four future quarters from the same gated JEPA features as the parent."""

    def __init__(self) -> None:
        super().__init__()
        # Differences of opposite signed views encode the three inclination components.
        self.angle = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 4))
        self.axial = nn.Sequential(nn.Linear(192, 48), nn.SiLU(), nn.Linear(48, 8))
        hidden = nn.Linear(16, 24)
        residual = nn.Linear(24, 4)
        nn.init.zeros_(residual.weight)
        nn.init.zeros_(residual.bias)
        self.effect = nn.Sequential(hidden, nn.SiLU(), residual)

    def outputs(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.decode_load(self.representation(x, expert))

    def decode_load(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        signed = self.angle(z[:, 1:]).view(len(z), 3, 2, 4)
        angle = 0.5 * (signed[:, :, 0] - signed[:, :, 1])
        axial = self.axial(z[:, 3:5].flatten(1)).view(len(z), 2, 4)
        axis = AXES.to(z)
        height = axis[:, 1][None, :, None]
        features = torch.cat(
            [axis @ angle, height * axial[:, :1], height * axial[:, 1:], (axis @ angle).abs()], 2
        )
        logits, q, k = self.readout(z).split([4, 16, 16], 2)
        forecast = (logits + self.effect(features)).transpose(1, 2)
        proxy = torch.cat([angle, axial], 1).transpose(1, 2)
        return forecast, F.normalize(q, dim=2), F.normalize(k, dim=2), proxy

    def forward(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, q, k, _ = self.outputs(x, expert)
        return logits, q, k
