"""Integrate predicted axial and transverse motion in four 250 ms intervals.

Estimates include tracking error, aerodynamic effects and sensor bias. Only
velocity and orientation through the issue time are available to the model.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_load import Load, targets, objective as load_loss
from .instrument_motion import AXES

MODES = ("axial", "carry", "learned")


def _transverse(force: Tensor, up: Tensor) -> Tensor:
    return force - up * (up * force).sum(-1, keepdim=True)


def blocks(samples: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n = len(samples)
    up = samples[:, 1:, 3:].reshape(n, -1, 5, 3)
    valid = (up.norm(dim=3) - 1).abs().lt(0.01).all(2)
    mean = up.mean(2)
    axis = F.normalize(mean, dim=2)
    force = samples[:, ::5, :3].diff(dim=1) * 4 + samples.new_tensor([0, 9.81, 0])
    axial = (force * axis).sum(2, keepdim=True)
    return mean, axial, _transverse(force, axis), valid


def history(h: Tensor) -> Tensor:
    if h.shape != (len(h), 21, 6) or not h.isfinite().all():
        raise ValueError("Expected one measured second of motion")
    up, axial, side, valid = blocks(h)
    ok = valid.all(1, keepdim=True)
    return torch.cat([h[:, -1, :3], up[:, -1], axial[:, -1], side.mean(1), ok.to(h)], 1)


def labels(series: Tensor, thrust: Tensor | None) -> Tensor:
    measured = targets(series, thrust)
    _, _, side, valid = blocks(series)
    ok = valid[:, :4].all(1, keepdim=True) & valid[:, 4:]
    delta = side[:, 4:] - side[:, :4].mean(1, keepdim=True)
    # A missing interval invalidates velocities integrated across that interval.
    velocity = series[:, 25::5, :3].masked_fill(~ok.long().cumprod(1).bool()[:, :, None], torch.nan)
    return torch.cat([measured, delta.masked_fill(~ok[:, :, None], torch.nan), velocity], 2)


def integrate(obs: Tensor, forecasts: Tensor, mode: str) -> Tensor:
    if mode not in MODES or obs.shape != (len(obs), 11) or forecasts.shape != (len(obs), 4, 8):
        raise ValueError("Incomplete or unrecognized force forecast")
    delta = forecasts.clamp(-5, 5).sinh()
    up = F.normalize(obs[:, None, 3:6] + delta[:, :, :3] / 9.81, dim=2)
    axial = obs[:, None, 6:7] + delta[:, :, 3:4]
    acceleration = up * axial - obs.new_tensor([0, 9.81, 0])
    if mode == "carry":
        acceleration = acceleration + obs[:, None, 7:10]
    if mode == "learned":
        acceleration = acceleration + _transverse(obs[:, None, 7:10] + delta[:, :, 5:8], up)
    return obs[:, None, :3] + 0.25 * acceleration.cumsum(1)


def objective(z: Tensor, y: Tensor, obs: Tensor) -> Tensor:
    if y.shape != (len(z), 4, 11):
        raise ValueError("Expected aligned acceleration and velocity targets")

    def robust(estimate: Tensor, truth: Tensor) -> Tensor:
        mask = truth.isfinite()
        error = F.smooth_l1_loss(estimate, truth.masked_fill(~mask, 0), beta=0.2, reduction="none")
        return (error * mask).sum() / mask.sum().clamp_min(1)

    aux = load_loss(z[:, :, :5], y[:, :, :5], "load")
    side = robust(z[:, :, 5:], y[:, :, 5:8].asinh())
    velocity = robust(integrate(obs, z, "learned").asinh(), y[:, :, 8:].asinh())
    return aux + side + velocity


class Force(Load):
    """All arms fit identical targets. Only the motion fed into the classifier changes."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown acceleration model")
        self.mode = mode
        self.side = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 4))
        hidden = nn.Linear(16, 32)
        adjustment = nn.Linear(32, 4)
        nn.init.zeros_(adjustment.weight)
        nn.init.zeros_(adjustment.bias)
        self.scorer = nn.Sequential(hidden, nn.SiLU(), adjustment)

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), 185):
            raise ValueError("Missing measured motion")
        obs = x[:, 174:]
        z = self.representation(x[:, :174], expert)
        base, q, k, proxy = self.decode_load(z)
        views = self.side(z[:, 1:]).view(len(z), 3, 2, 4)
        diff = 0.5 * (views[:, :, 0] - views[:, :, 1]).transpose(1, 2)
        forecasts = torch.cat([proxy, diff], 2)
        v = integrate(obs, forecasts, self.mode)
        # Separate evidence for absolute speed, gain since issue and the stationary class.
        axes = AXES.to(v)
        proj = axes @ v.transpose(1, 2)
        gain = axes @ (v - obs[:, None, :3]).transpose(1, 2)
        speed = v.norm(dim=2)[:, None].expand_as(proj)
        hold = 1 - axes.norm(dim=1)[None, :, None]
        features = torch.cat([proj, gain, speed, speed * hold], 2).asinh()
        shift = self.scorer(features).transpose(1, 2) * obs[:, None, 10:]
        return base + shift, q, k, forecasts

    def forward(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, q, k, _ = self.estimate(x, expert)
        return logits, q, k
