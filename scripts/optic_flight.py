"""Image motion between past camera exposures for route-free direction forecasts."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .compass_flight import Compass
from .flight_update import segments
from .stereo_flight import AGE_NS, AXES

MODES = ("blind", "rotation", "flow")


def exposure(times: np.ndarray, tick: int, issued: int, stamp: int) -> int:
    if (
        not 0 <= tick < len(times)
        or int(times[tick]) != issued
        or not AGE_NS[0] <= issued - stamp <= AGE_NS[1]
    ):
        raise ValueError("Future, stale or misaligned frame")
    pose = int(times.searchsorted(stamp, side="right")) - 1
    if not 0 <= pose <= tick:
        raise ValueError("Missing past pose")
    return pose


def rays(normalized: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Lift undistorted feature coordinates into a common world frame."""
    if (
        normalized.shape != (len(normalized), 2)
        or rotation.shape != (3, 3)
        or not np.isfinite(normalized).all()
        or not np.isfinite(rotation).all()
    ):
        raise ValueError("Expected finite camera geometry")
    v = np.column_stack((normalized, np.ones(len(normalized)))) @ rotation.T
    return np.asarray(v / np.linalg.norm(v, axis=1, keepdims=True))


def motion(
    before: np.ndarray,
    after: np.ndarray,
    dt: float,
    velocity: np.ndarray,
    *,
    transverse: bool = False,
) -> np.ndarray:
    """Summarize world ray changes and signed approach rates by direction.

    On a stationary surface, angular flow equals minus the transverse velocity
    divided by range. Near the focus of expansion, range is ill-conditioned.
    """
    if (
        before.shape != (len(before), 3)
        or after.shape != before.shape
        or velocity.shape != (3,)
        or not 0.15 <= dt <= 0.35
        or not np.isfinite(velocity).all()
        or any(not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4) for v in (before, after))
    ):
        raise ValueError("Invalid ray observations")
    out = np.zeros((7, 10), np.float32)
    if not len(before):
        return out
    mid = (before + after) * 0.5
    mid /= np.linalg.norm(mid, axis=1, keepdims=True).clip(0.01)
    flow = (after - before) / dt
    along = mid @ velocity
    side = velocity - along[:, None] * mid
    power = (side**2).sum(1)
    rate = -(flow * side).sum(1) * along / power.clip(0.04)
    magnitude = np.linalg.norm(flow, axis=1)
    signed = flow @ AXES.T
    for j, axis in enumerate(AXES):
        projection = signed[:, j]
        if transverse and j:
            # Translation projects onto the tangent plane of each viewing ray.
            # Reject rays too close to the motion axis to constrain that component.
            leverage = 1.0 - (mid @ axis) ** 2
            mask = leverage >= 0.3
            projection = -projection / leverage.clip(0.3)
        else:
            mask = mid @ axis > 0.3 if j else np.ones(len(mid), bool)
        if mask.sum() < 5:
            continue
        valid = mask & (power >= 0.04)
        rates = rate[valid].clip(-4, 4) if valid.sum() >= 5 else np.zeros(1)
        out[j] = [
            mask.mean(),
            *np.quantile(projection[mask], [0.2, 0.5, 0.8]),
            *np.quantile(magnitude[mask], [0.5, 0.9]),
            *np.quantile(rates, [0.1, 0.5, 0.9]),
            rates.mean(),
        ]
    return out


def flow_history(x: Tensor, flights: list[str], stride: int) -> Tensor:
    if stride not in (1, 4) or x.shape != (len(flights), 7, 16) or not x.isfinite().all():
        raise ValueError("Expected complete per-decision visual inputs")
    earlier = torch.zeros_like(x)
    for a, b in segments(flights):
        if b - a > stride:
            earlier[a + stride : b] = x[a : b - stride]
    return torch.cat((x, earlier), 2)


def predictors(base: Tensor, x: Tensor, visual: Tensor, mode: str) -> Tensor:
    if mode not in MODES or visual.shape != (len(x), 7, 32) or not visual.isfinite().all():
        raise ValueError("Incomplete flight observations")
    if mode == "blind":
        visual = torch.zeros_like(visual)
    elif mode == "rotation":
        visual = visual.view(len(x), 7, 2, 16).clone()
        visual[:, :, :, 6:] = 0
        visual = visual.flatten(2)
    axes = x.new_tensor(AXES)
    v = x[:, 174:177]
    along = v @ axes.T
    speed = v.norm(dim=1, keepdim=True).expand_as(along)
    vertical = axes[None, :, 1].expand_as(along)
    info = torch.stack(
        (along, speed, vertical, vertical.abs(), axes.norm(dim=1).expand_as(along)), 2
    )
    return torch.cat(
        [info.asinh(), visual.asinh(), F.log_softmax(base, dim=2).transpose(1, 2).asinh()], 2
    )


def readout() -> nn.Sequential:
    last = nn.Linear(24, 4)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(41, 24), nn.SiLU(), last, nn.Tanh())


class Optic(Compass):
    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("Unknown vision control")
        super().__init__(True)
        self.vision = mode
        self.correction = readout()

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), 740 + 7 * 32):
            raise ValueError("Incorrect vision feature width")
        base, q, k, z = super().estimate(x[:, :740], expert)
        inputs = predictors(base, x, x[:, 740:].reshape(len(x), 7, 32), self.vision)
        return base + 1.5 * self.correction(inputs).transpose(1, 2), q, k, z
