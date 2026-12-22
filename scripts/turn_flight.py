"""Learn changes of direction from measured motion without plans or controls."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .px4_trial import SECOND
from .sequence_flight import Window
from .stereo_flight import AXES
from .tilt_flight import LAGS, STEPS, TiltReadout, px4_normal
from .train_flight import directions


def expanded_window(
    t: np.ndarray, v: np.ndarray, attitude_t: np.ndarray, q: np.ndarray, anchors: np.ndarray
) -> tuple[Window, Tensor, int]:
    """Expand training clocks only. Preserve every original anchor even across a gap."""
    if (
        t.dtype != np.int64
        or t.ndim != 1
        or len(t) < 2
        or (np.diff(t) <= 0).any()
        or v.shape != (len(t), 3)
        or not np.isfinite(v).all()
        or anchors.ndim != 1
        or not len(anchors)
        or anchors.dtype != np.int64
        or (np.diff(anchors) != SECOND).any()
        or anchors[0] - t[0] < 60 * SECOND
        or t[-1] - anchors[-1] < 30 * SECOND
    ):
        raise ValueError("Incomplete PX4 training segment")
    grid = np.arange(anchors[0] - 59 * SECOND, anchors[-1] + 29 * SECOND + 1, 100_000)
    at = grid[:, None] + np.r_[np.arange(-20, 1) * 50_000, np.arange(1, 5) * 250_000]
    vi = t.searchsorted(at, side="right") - 1
    fresh = ((at - t[vi]) <= 100_000).all(axis=1)
    keep = fresh | np.isin(grid, anchors)
    ids = np.searchsorted(grid[keep], anchors)
    observed = v[vi[keep]][:, :, [1, 2, 0]] * np.array([1, -1, -1], dtype=np.float32)
    velocity = torch.as_tensor(observed, dtype=torch.float32)
    normal, valid = px4_normal(attitude_t, q, at[keep, :STEPS])
    history = torch.cat([normal, velocity[:, :STEPS]], 1)
    mask = torch.cat([valid, torch.ones_like(valid)], 1)
    return (history, mask, velocity[:, STEPS:]), torch.from_numpy(ids), int((~keep).sum())


def conditional(logits: Tensor, prior: Tensor, current: Tensor) -> Tensor:
    """Factor each forecast into staying versus changing, then which way."""
    mask = F.one_hot(current, 7).bool()[:, None]
    idx = current[:, None, None].expand(-1, prior.size(1), 1)
    stay = logits.gather(2, idx) - prior.masked_fill(mask, -torch.inf).logsumexp(2, keepdim=True)
    alternatives = F.log_softmax(logits.masked_fill(mask, -torch.inf), dim=2)
    return torch.where(mask, F.logsigmoid(stay), F.logsigmoid(-stay) + alternatives)


class TurnReadout(TiltReadout):
    def __init__(self) -> None:
        super().__init__(True, extra_width=5 * (len(LAGS) - 1))

    def inputs(self, history: Tensor, valid: Tensor) -> Tensor:
        features = super().inputs(history, valid)
        v = history[:, [-1 - i for i in LAGS[1:]]]
        now = history[:, -1:]
        dt = v.new_tensor(LAGS[1:])[None, :, None] / 20
        a = (now - v) / dt
        # Resolve horizontal acceleration into the part that changes speed
        # and the part that bends the trajectory. The projection damps near rest.
        horizontal = v * v.new_tensor([1, 0, 1])
        along = (a * horizontal).sum(2, keepdim=True) / (
            horizontal.square().sum(2, keepdim=True) + 0.04
        )
        sideways = a * v.new_tensor([1, 0, 1]) - horizontal * along
        projected = now + 0.5 * a
        axes = v.new_tensor(AXES).T
        margin = projected @ axes - projected.abs().amax(2, keepdim=True)
        margin[:, :, 0] += 0.25
        shared = torch.cat([along, a[:, :, 1:2], horizontal.norm(dim=2, keepdim=True)], 2)
        local = torch.cat([sideways @ axes, margin], 1).transpose(1, 2)
        extra = torch.cat([local, shared.flatten(1)[:, None].expand(-1, 7, -1)], 2)
        return torch.cat([features, extra.asinh()], 2)

    def forward(
        self, history: Tensor, valid: Tensor, prior: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        logits, projected, latent = super().forward(history, valid, prior)
        return conditional(logits, prior, directions(history[:, -1])), projected, latent
