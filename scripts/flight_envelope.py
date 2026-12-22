"""Bounded, route-free geometry from the aircraft's own observed velocities."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .flight_impulse import Impulse, WIDTH
from .flight_update import segments
from .instrument_motion import AXES

MODES = ("blind", "history")
LAGS = (4, 12, 32)
FEATURES = len(LAGS) * 6


def visited(prefix: Tensor, ids: list[str], stride: int) -> Tensor:
    """Signed positions are relative to the current observation. Never use future velocity."""
    if (
        stride not in (1, 20)
        or prefix.shape != (len(ids), 21, 6)
        or not ids
        or not prefix.is_floating_point()
        or not torch.isfinite(prefix).all()
    ):
        raise ValueError("Expected observed flight histories only")
    v = prefix[:, :, :3]
    delta = ((v[:, 1:] + v[:, :-1]) * 0.025).sum(1)
    first = []
    for a, b in segments(ids):
        if b - a > stride and not torch.equal(v[a : b - stride, -1], v[a + stride : b, 0]):
            raise ValueError("Discontinuous motion")
        first.extend([a] * (b - a))
    # Keep 20 independent phases in dense training, the same timing as 1 Hz replay.
    origin = torch.arange(len(ids), device=v.device)[:, None]
    idx = origin - stride * torch.arange(max(LAGS), device=v.device)
    valid = idx >= torch.tensor(first, device=v.device)[:, None]
    step = delta[idx.clamp_min(0)] * valid.unsqueeze(-1)
    past = -step.cumsum(1)
    axes = AXES.to(v).T
    signed = past @ axes
    travel = (step @ axes).abs()
    radius = past.norm(dim=2, keepdim=True)
    result = []
    for n in LAGS:
        count = valid[:, :n].sum(1, keepdim=True)
        x = signed[:, :n]
        result.extend(
            [
                x[:, -1],
                x.amax(1).clamp_min(0),
                x.amin(1).clamp_max(0),
                (x * valid[:, :n, None]).sum(1) / count,
                travel[:, :n].sum(1) / count,
                ((radius[:, :n] * valid[:, :n, None]).sum(1) / count).expand(-1, 7),
            ]
        )
    return torch.stack(result, 2).asinh()


class Envelope(Impulse):
    def __init__(self, arm: str):
        if arm not in MODES:
            raise ValueError("Unknown trial arm")
        super().__init__("impulse")
        self.arm = arm
        self.spatial = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, WIDTH))

    def predict(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        core, imu, relative = x.split([174, 7 * WIDTH, 7 * FEATURES], 1)
        if self.arm == "blind":
            relative = torch.zeros_like(relative)
        adjustment = self.spatial(relative.reshape(-1, 7, FEATURES))
        return super().predict(torch.cat([core, imu + adjustment.flatten(1)], 1), expert)
