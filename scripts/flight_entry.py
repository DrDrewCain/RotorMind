"""Predict entry into each direction, then whether it holds at one second."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_brake import CONTEXT
from .flight_lift import Lift
from .instrument_motion import AXES
from .train_flight import directions

ARMS = ("terminal", "arrival", "presence")
# First observed in quarters 0..3, never reached (4), or already present (5).
NEVER = 4
PRESENT = 5
SIZE = 21 * 3 + 6


def classes(history: Tensor) -> Tensor:
    return directions(history[:, -1, :3])


def arrivals(v: Tensor) -> tuple[Tensor, Tensor]:
    """Training targets only. The first sample is the forecast issue time."""
    if v.shape != (len(v), 21, 3) or not v.isfinite().all():
        raise ValueError("Expected 21 measured velocities")
    path = directions(v.flatten(0, 1)).reshape(-1, 21)
    hits = F.one_hot(path[:, 1:], 7).bool()
    first = torch.where(hits.any(1), hits.long().argmax(1) // 5, NEVER)
    return path[:, -1], first.scatter(1, path[:, :1], PRESENT)


def observations(h: Tensor, prior: Tensor) -> Tensor:
    """Signed speeds, distance to the winning speed, tilt and parent forecasts."""
    if (
        h.shape != (len(h), 21, 6)
        or prior.shape != (len(h), 4, 7)
        or not h.isfinite().all()
        or not prior.isfinite().all()
    ):
        raise ValueError("Expected one second of measured motion and four forecasts")
    axes = AXES.to(h)
    speed = h[:, :, :3] @ axes.T
    speed[:, :, 0] = 0.25
    gap = speed - speed.amax(2, keepdim=True)
    tilt = (h[:, :, 3:] - axes[3]) @ axes.T
    kind = torch.stack([axes[:, 1], axes.norm(dim=1)], 1)
    time = torch.cat([speed, gap, 9.81 * tilt, prior], 1).asinh()
    return torch.cat((time.transpose(1, 2), kind.expand(len(h), -1, -1)), 2)


def readout(z: Tensor, now: Tensor) -> Tensor:
    """Log marginal probability for each mode before seven-way normalization."""
    if z.shape != (len(now), 7, 10) or now.ndim != 1:
        raise ValueError("Expected one set of arrival and endpoint logits per direction")
    when = z[:, :, :5].log_softmax(-1)
    ends = F.logsigmoid(z[:, :, 5:])
    future = (when[:, :, :4] + ends[:, :, :4]).logsumexp(-1)
    return torch.where(F.one_hot(now, 7).bool(), ends[:, :, 4], future)


def loss(
    z: Tensor, now: Tensor, terminal: Tensor, first: Tensor, mode: str
) -> tuple[Tensor, Tensor]:
    if mode not in ARMS or not torch.equal(first == PRESENT, F.one_hot(now, 7).bool()):
        raise ValueError("Inconsistent issue class or treatment")
    pred = readout(z, now)
    obj = F.cross_entropy(pred, terminal)
    if mode != "terminal":
        absent = first != PRESENT
        obj = obj + 0.3 * F.cross_entropy(z[:, :, :5][absent], first[absent])
    if mode == "presence":
        # Only reached modes have a meaningful conditional endpoint target.
        visited = first != NEVER
        index = first.clamp_max(4)
        estimate = z[:, :, 5:].gather(2, index[:, :, None]).squeeze(-1)
        target = F.one_hot(terminal, 7).to(z)
        obj = obj + 0.3 * F.binary_cross_entropy_with_logits(estimate[visited], target[visited])
    return pred, obj


class Entry(Lift):
    def __init__(self, parent: Lift) -> None:
        super().__init__()
        self.load_state_dict(parent.state_dict())
        self.requires_grad_(False).eval()
        self.entry = nn.Sequential(
            nn.Linear(SIZE, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 10),
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), CONTEXT + 126):
            raise ValueError("Expected parent features and 21 observed states")
        prior, q, k, z = super().estimate(x[:, :CONTEXT], expert)
        history = x[:, CONTEXT:].reshape(len(x), 21, 6)
        end = readout(self.entry(observations(history, prior)), classes(history))
        return torch.cat((prior[:, :3], end[:, None]), 1), q, k, z
