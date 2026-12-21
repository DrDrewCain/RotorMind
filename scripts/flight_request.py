"""Learn a latent controller request. Only past motion enters the forecaster."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_revision import signals
from .flight_update import segments
from .harmonic_flight import Harmonic
from .train_flight import directions


def requests(t: np.ndarray, v: np.ndarray, anchors: np.ndarray) -> Tensor:
    """Labels only. Never skip a newer incomplete request to recover an old one."""
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or (np.diff(t) <= 0).any()
        or v.shape != (len(t), 3)
        or anchors.dtype != np.int64
        or anchors.ndim != 1
    ):
        raise ValueError("Invalid controller stream")
    result = torch.full((len(anchors),), -1, dtype=torch.long)
    if len(t):
        ix = t.searchsorted(anchors, side="right") - 1
        ok = (ix >= 0) & (anchors - t[ix] < 250000) & np.isfinite(v[ix]).all(1)
        # PX4 local NED to the benchmark's east, up, south frame.
        obs = torch.as_tensor(v[ix[ok]][:, [1, 2, 0]], dtype=torch.float32)
        result[ok] = directions(obs * obs.new_tensor([1, -1, -1]))
    return result


def rotate(labels: Tensor, flights: list[str]) -> tuple[Tensor, Tensor]:
    """Scramble only observed training labels, preserving missingness and aircraft."""
    if labels.shape != (len(flights),) or ((labels < -1) | (labels > 6)).any():
        raise ValueError("Invalid directions")
    other = labels.clone()
    valid = torch.zeros_like(labels, dtype=torch.bool)
    for a, z in segments(flights):
        ix = torch.where(labels[a:z] >= 0)[0] + a
        if len(ix) >= 4:
            # PX4Forecast anchors are one second apart.
            other[ix] = labels[ix.roll(len(ix) // 2)]
            valid[ix] = True
    return other, valid


def classify(ref: Tensor, now: Tensor, target: Tensor) -> dict[str, Tensor]:
    """Post-score diagnostic on a 20 Hz request grid from issue through +1 s."""
    if (
        ref.shape != (len(now), 21)
        or now.shape != target.shape
        or now.ndim != 1
        or ((ref < -1) | (ref > 6)).any()
    ):
        raise ValueError("Expected full controller paths")
    valid = (ref >= 0).all(1)
    changed = valid & (now != target)
    match = ref == target[:, None]
    announced = match[:, 0]
    early = match[:, :11].any(1)
    ever = match.any(1)
    return dict(
        missing=~valid,
        steady=valid & ~changed,
        at_issue=changed & announced,
        early=changed & early & ~announced,
        late=changed & ever & ~early,
        never=changed & ~ever,
    )


def joint(base: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
    """Marginalize over seven possible midpoint requests for every final direction."""
    if base.shape != (len(z), 4, 7) or z.shape != (len(z), 7, 4):
        raise ValueError("Missing signed-axis scores")
    endpoint, request, same, opposite = z.unbind(-1)
    # Allow persistence, braking, and reversal to have distinct likelihoods.
    ix = torch.arange(7, device=z.device)
    reverse = ix.new_tensor([-1, 2, 1, 4, 3, 6, 5])
    stay = (ix[:, None] == ix).to(z)
    turn = (reverse[:, None] == ix).to(z)
    compatibility = (1.5 + same[:, :, None]) * stay + opposite[:, :, None] * turn
    mass = (base[:, -1] + endpoint)[:, :, None] + compatibility.log_softmax(2) + request[:, None]
    pred = mass.logsumexp(2)
    return torch.cat((base[:, :3], pred[:, None]), 1), mass.logsumexp(1)


def auxiliary(pred: Tensor, controller: Tensor, y: Tensor, ref: Tensor, valid: Tensor) -> Tensor:
    loss = F.cross_entropy(pred[:, -1], y)
    if valid.dtype != torch.bool or valid.shape != y.shape or ref.shape != y.shape:
        raise ValueError("Invalid request mask")
    if not valid.any():
        return loss
    return torch.add(loss, F.cross_entropy(controller[valid], ref[valid]), alpha=0.35)


class Movement(Harmonic):
    def __init__(self) -> None:
        super().__init__("phase")
        last = nn.Linear(48, 4)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.switch = nn.Sequential(
            nn.Linear(106, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), last
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        prior, q, k, z = super().estimate(x, expert)
        pred, _ = joint(prior, self.switch(signals(x, prior)))
        return pred, q, k, z
