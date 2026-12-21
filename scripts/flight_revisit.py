"""Match local velocity fields on earlier passages through the same space."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_revision import signals
from .flight_update import segments
from .harmonic_flight import Harmonic
from .instrument_motion import AXES
from .train_flight import directions

RULES = ("blind", "velocity", "spatial")
HORIZON = 96
WIDTH = 16
BASE = 1013


def _summarize(cost: Tensor, endpoint: Tensor, valid: Tensor) -> Tensor:
    """Pool historical exits for velocity-only and location-aware matching."""
    mask = valid[:, None]
    covered = mask.any(-1, keepdim=True)
    # Empty histories have no votes, even for the stationary class.
    d = cost.masked_fill(~mask, torch.inf)
    best = torch.where(covered, d.amin(-1, keepdim=True), 0.0)
    w = ((best - d) * 0.5).exp()
    w = w / w.sum(-1, keepdim=True).clamp_min(1)
    labels = directions(endpoint.flatten(0, 1)).reshape(valid.shape)
    votes = w @ F.one_hot(labels, 7).to(w)
    projection = endpoint @ AXES.to(endpoint).T
    margin = projection - endpoint.abs().amax(-1, keepdim=True)
    margin[:, :, 0] += 0.25
    mean = w @ projection
    spread = (w @ projection.square() - mean.square()).clamp_min(0)
    confidence = (
        best,
        (w * cost).sum(-1, keepdim=True),
        -(w * w.clamp_min(1e-12).log()).sum(-1, keepdim=True),
        w.amax(-1, keepdim=True),
    )
    fields = (mean, votes, w @ margin, spread, *(x.expand_as(mean) for x in confidence))
    return torch.stack(fields, -1).transpose(1, 2)


def _match(v: Tensor, position: Tensor, query: Tensor) -> Tensor:
    # Keys must have a full second of observations on BOTH sides, and the
    # continuation must end before or at the start of the current history.
    lag = torch.arange(40, HORIZON * 20 + 1, 5, device=v.device)
    anchor = query[:, None] - lag
    valid = anchor >= 20
    key = anchor.clamp_min(20)
    current = v[query, None]
    speed = current.norm(dim=-1)
    velocity_scale = (0.2 + 0.3 * speed).square()
    offset = (position[key] - position[query, None]).to(v)
    location = offset.square().sum(-1) / (0.35 + 0.5 * speed).square()
    result = []
    for sign in (1, -1):
        error = (current - sign * v[key]).square().sum(-1)
        for dt in (10, 20):
            delta = v[query - dt, None] - sign * v[key - sign * dt]
            error = error + 0.5 * delta.square().sum(-1)
        error = error / velocity_scale
        cost = torch.stack((error, error + location), 1)
        result.append(_summarize(cost, sign * v[key + sign * 20], valid))
    return torch.cat(result, -1)


def retrieval(h: Tensor, ids: list[str], hop: int) -> Tensor:
    """A 4 Hz bank over the last 96 s. No timestamps or absolute poses."""
    if (
        hop not in (1, 20)
        or not ids
        or h.shape != (len(ids), 21, 3)
        or not h.is_floating_point()
        or not h.isfinite().all()
    ):
        raise ValueError("Invalid observed velocities")
    result = h.new_zeros(len(h), 7, 2, WIDTH)
    for a, z in segments(ids):
        if not torch.equal(h[a : z - 1, hop:], h[a + 1 : z, :-hop]):
            raise ValueError("Noncontiguous velocity history")
        v = torch.cat((h[a, :-hop], h[a:z, -hop:].reshape(-1, 3)))
        if len(v) < 61:
            continue
        # Double precision avoids drift in relative offsets on long flights.
        step = (v[:-1].double() + v[1:].double()) * 0.025
        position = F.pad(step.cumsum(0), (0, 0, 1, 0))
        ticks = torch.arange(20, len(v), hop, device=h.device)
        for i in range(0, len(ticks), 256):
            query = ticks[i : i + 256]
            result[a + i : a + i + len(query)] = _match(v, position, query)
    return result


def select_memory(features: Tensor, mode: str) -> Tensor:
    if mode not in RULES or features.shape != (len(features), 7, 2, WIDTH):
        raise ValueError("Unknown memory mode or shape")
    if mode == "blind":
        return torch.zeros_like(features[:, :, 0])
    return features[:, :, 1 if mode == "spatial" else 0]


class PhaseOnly(Harmonic):
    """The unmodified reference sees exactly its original inputs."""

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return super().estimate(x[:, :BASE], expert)


class Revisit(Harmonic):
    def __init__(self, mode: str) -> None:
        if mode not in RULES:
            raise ValueError("Unknown memory mode")
        super().__init__("phase")
        self.reader_mode = mode
        last = nn.Linear(48, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.reader = nn.Sequential(
            nn.Linear(106 + WIDTH, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            last,
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        past, neighborhood = x.split([BASE, 7 * 2 * WIDTH], 1)
        prior, q, k, z = super().estimate(past, expert)
        memory = select_memory(neighborhood.reshape(-1, 7, 2, WIDTH), self.reader_mode)
        inputs = torch.cat([signals(past, prior), memory.asinh()], -1)
        endpoint = prior[:, -1] + self.reader(inputs).squeeze(-1)
        return torch.cat((prior[:, :3], endpoint[:, None]), 1), q, k, z
