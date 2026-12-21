"""Causal braking distance and reversal memory in each signed direction."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_lift import Lift, SPATIAL, STATE, supplement as lift_features
from .flight_update import segments
from .instrument_motion import AXES

CONTEXT = SPATIAL + STATE
RULES = ("blind", "extent", "brake")
SECONDS = (4, 16, 64)
WIDTH = 12


def _features(x: Tensor, v: Tensor, valid: Tensor) -> Tensor:
    # Samples start at issue and proceed backwards in quarter-second steps.
    edge = x.masked_fill(~valid, -torch.inf).amax(1)
    depth = -x.masked_fill(~valid, torch.inf).amin(1)
    u = v[:, 0]
    outward = u.clamp_min(0)
    reach = edge + depth
    prior, later = v[:, 1:], v[:, :-1]
    decel = (prior - later.clamp_min(0)) * 4
    slowing = valid[:, 1:] & (prior > 0.05) & (decel > 0.05)
    # Shrink estimates on short tracks toward 1 m/s² (four quarter-second observations).
    typical = (4 + decel.masked_fill(~slowing, 0).sum(1)) / (4 + slowing.sum(1))
    distance = 0.5 * outward.square() / typical
    turns = valid[:, 1:] & (prior > 0.05) & (later <= 0)
    count = turns.sum(1)
    i = turns.long().argmax(1, keepdim=True)
    last = x.gather(1, i).squeeze(1).masked_fill(count == 0, 0)
    age = (0.25 * i.squeeze(1)).masked_fill(count == 0, 0)
    features = torch.stack(
        (
            edge,
            depth,
            edge - outward,
            edge / (0.05 + reach),
            typical,
            distance,
            count,
            last,
            age,
            edge - distance,
            last - distance,
            (prior - later).masked_fill(~slowing, 0).amax(1) * 4,
        ),
        2,
    )
    features[:, 0] = 0
    return features


def memory(h: Tensor, ids: list[str], hop: int) -> Tensor:
    """Learn turning statistics from a bounded segment of integrated velocity."""
    if (
        hop not in (1, 20)
        or not ids
        or h.shape != (len(ids), 21, 3)
        or not h.is_floating_point()
        or not h.isfinite().all()
    ):
        raise ValueError("Expected complete chronological velocity histories")
    result = h.new_empty((len(ids), 7, len(SECONDS), WIDTH))
    lag = torch.arange(0, 20 * max(SECONDS) + 1, 5, device=h.device)
    for a, z in segments(ids):
        if not torch.equal(h[a : z - 1, hop:], h[a + 1 : z, :-hop]):
            raise ValueError("Discontinuous observations")
        raw = torch.cat((h[a, :-hop], h[a:z, -hop:].reshape(-1, 3)))
        v = raw @ AXES.to(h).T
        step = (v[1:].double() + v[:-1].double()) * 0.025
        position = F.pad(step.cumsum(0), (0, 0, 1, 0))
        for i, tick in enumerate(torch.arange(20, len(v), hop, device=h.device).split(256)):
            start = a + 256 * i
            idx = tick[:, None] - lag
            valid = (idx >= 0).unsqueeze(-1)
            speed = v[idx.clamp_min(0)]
            x = (position[idx.clamp_min(0)] - position[tick, None]).to(h)
            for j, seconds in enumerate(SECONDS):
                n = seconds * 4 + 1
                result[start : start + len(tick), :, j] = _features(
                    x[:, :n], speed[:, :n], valid[:, :n]
                )
    return result


def choose(state: Tensor, mode: str) -> Tensor:
    if mode not in RULES or state.shape != (len(state), 7, len(SECONDS), WIDTH):
        raise ValueError("Invalid treatment or turning history")
    if mode == "blind":
        return torch.zeros_like(state)
    if mode == "extent":
        return F.pad(state[..., :4], (0, WIDTH - 4))
    return state


def supplement(h: Tensor, ids: list[str], hop: int) -> Tensor:
    return torch.cat((lift_features(h, ids, hop), memory(h, ids, hop).flatten(1)), 1)


def inputs(x: Tensor, prior: Tensor) -> Tensor:
    v = x[:, 174:177]
    axes = AXES.to(v)
    projected = v @ axes.T
    speed = v.norm(dim=1, keepdim=True).expand_as(projected)
    up = axes[None, :, 1].expand_as(projected)
    kind = axes.norm(dim=1).expand_as(projected)
    meta = torch.stack((projected, speed, up, kind), 2)
    return torch.cat((meta, prior.transpose(1, 2), x[:, CONTEXT:].reshape(len(x), 7, -1)), 2)


def reader_input(x: Tensor, mode: str) -> Tensor:
    state = x[:, :, 8:].reshape(len(x), 7, len(SECONDS), WIDTH)
    return torch.cat((x[:, :, :8], choose(state, mode).flatten(2)), 2).asinh()


class Braking(Lift):
    def __init__(self, parent: Lift, mode: str) -> None:
        if mode not in RULES:
            raise ValueError("Invalid treatment")
        super().__init__()
        self.load_state_dict(parent.state_dict())
        self.requires_grad_(False).eval()
        self.treatment = mode
        last = nn.Linear(32, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.braking = nn.Sequential(
            nn.Linear(8 + WIDTH * len(SECONDS), 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            last,
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), CONTEXT + 7 * WIDTH * len(SECONDS)):
            raise ValueError("Missing directional history")
        prior, q, k, z = super().estimate(x[:, :CONTEXT], expert)
        correction = self.braking(reader_input(inputs(x, prior), self.treatment))
        endpoint = prior[:, -1] + correction[:, :, 0]
        return torch.cat([prior[:, :3], endpoint[:, None]], 1), q, k, z
