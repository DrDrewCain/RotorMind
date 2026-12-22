"""Continuous joint embedding of measured motion. Research replay only."""

from __future__ import annotations
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from src.world.jepa import Encoder, Predictor
from .diagnose_recorded import summary
from .train_flight import directions


def observed_actions(t: np.ndarray, a: np.ndarray, anchors: np.ndarray) -> Tensor:
    """Post-issue events for offline system identification only, never online input."""
    if t.ndim != 1 or a.shape != (len(t), 3) or anchors.ndim != 1 or (np.diff(t) <= 0).any():
        raise ValueError("Malformed action log")
    if not len(t):
        return torch.zeros(len(anchors), 20, 4)
    query = anchors[:, None] + np.arange(1, 21) * 50000
    ids = t.searchsorted(query, side="right") - 1
    valid = ids >= 0
    ids = ids.clip(min=0)
    valid &= (t[ids] > anchors[:, None]) & (query - t[ids] < 50000) & np.isfinite(a[ids]).all(2)
    return torch.tensor(
        np.concatenate([np.where(valid[..., None], a[ids], 0.0), valid[..., None]], 2),
        dtype=torch.float32,
    )


def probe(features: Tensor, y: Tensor, query: Tensor) -> Tensor:
    x = features.double()
    mu = x.mean(0)
    scale = x.std(0).clamp_min(1e-6)
    x = (x - mu) / scale
    target = y.double()
    avg = target.mean(0)
    w = torch.linalg.solve(
        x.T @ x + 0.001 * len(x) * torch.eye(x.size(1), dtype=x.dtype), x.T @ (target - avg)
    )
    result: Tensor = (((query.double() - mu) / scale) @ w + avg).float()
    return result


def velocity_metrics(now: Tensor, target: Tensor, v: Tensor) -> dict:
    err = (v - target).square().sum(1)
    reference = (now - target).square().sum(1)
    d = summary(directions(target), directions(now), directions(v))
    return dict(
        **d,
        vector_rmse=float(err.mean().sqrt()),
        mean_vector_error=float(err.sqrt().mean()),
        vertical_mae=float((v[:, 1] - target[:, 1]).abs().mean()),
        skill=float(1 - err.sum() / reference.sum()) if reference.sum() > 0 else None,
    )


def inputs(h: Tensor) -> Tensor:
    # The final measured vector remains explicit to avoid throwing away speed.
    v = h[..., :3]
    return torch.cat([v.asinh(), (v - v[..., -1:, :]).asinh(), h[..., 3:] * 3], -1).flatten(-2)


class Dynamics(nn.Module):
    """Encode one second, then roll out four 250 ms steps without teacher forcing."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder(21 * 9, 64, 128)
        self.step = Predictor(64, 25, 128)
        self.velocity = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))

    def rollout(self, h: Tensor, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if h.ndim != 3 or h.shape[1:] != (21, 6) or u.shape != (len(h), 4, 25):
            raise ValueError("Expected motion history and four action blocks")
        z = self.encoder(inputs(h))
        first = z
        states = []
        for action in u.unbind(1):
            z = self.step(z, action)
            states.append(z)
        path = torch.stack(states, 1)
        y = h[:, -1:, :3] + self.velocity(path) - self.velocity(first)[:, None]
        return first, path, y

    def forward(self, h: Tensor) -> Tensor:
        return self.rollout(h, h.new_zeros(len(h), 4, 25))[2]

    def conditional(self, h: Tensor, u: Tensor) -> Tensor:
        """Offline comparison, supplied commands are unknown at forecast time."""
        return self.rollout(h, u)[2]


def loss(net: Dynamics, teacher: nn.Module, series: Tensor, u: Tensor) -> Tensor:
    first, path, y = net.rollout(series[:, :21], u)
    v = series[:, 20::5, :3]
    with torch.no_grad():
        target = teacher(
            inputs(series[:, torch.arange(21)[None] + torch.arange(5, 21, 5)[:, None]])
        )
    match = F.smooth_l1_loss(path, target, beta=0.2)
    current = F.smooth_l1_loss(net.velocity(first), v[:, 0], beta=0.15)
    future = F.smooth_l1_loss(y, v[:, 1:], beta=0.15)
    return future + 0.4 * current + 0.25 * match + 0.02 * F.relu(0.2 - first.std(0)).mean()


def online(now: Tensor, previous_targets: Tensor, pred: Tensor, flights: list[str]) -> Tensor:
    """Delayed residual calibration. Never ingest the current forecast's outcome."""
    if (
        pred.shape != (len(flights), 4, 3)
        or previous_targets.shape != pred.shape
        or now.shape != (len(flights), 3)
    ):
        raise ValueError("Invalid forecast stream")
    corrected = torch.empty_like(pred)
    offset = torch.zeros_like(pred[0])
    for i, name in enumerate(flights):
        if i and name == flights[i - 1]:
            if not torch.equal(now[i], previous_targets[i - 1, -1]):
                raise ValueError("Previous horizon not yet confirmed")
            offset = 0.9 * offset + 0.1 * (previous_targets[i - 1] - pred[i - 1])
        else:
            offset.zero_()
        corrected[i] = pred[i] + offset
    return corrected
