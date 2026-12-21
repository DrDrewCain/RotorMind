"""Causal vertical state and event-balanced learning from real flight prefixes."""

from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .flight_revision import signals
from .flight_revisit import BASE, WIDTH, Revisit, retrieval, select_memory
from .flight_update import segments

RULES = ("airborne", "armed", "event")
STATE = 12
SPATIAL = BASE + 7 * 2 * WIDTH


def _state(v: Tensor, height: Tensor, ticks: Tensor) -> Tensor:
    index = ticks[:, None] - torch.arange(321, device=v.device)
    valid = index >= 0
    hist = v[index.clamp_min(0)]
    rel = (height[ticks, None] - height[index.clamp_min(0)]).to(v)
    speed: Tensor = hist.norm(dim=-1)

    def duration(threshold: float) -> Tensor:
        steady: Tensor = valid & (speed <= threshold)
        return (steady.int().cumprod(1).sum(1) - 1).clamp_min(0)

    still = duration(0.05)
    slow = duration(0.25)
    row = torch.arange(len(ticks), device=v.device)
    up = hist[:, :, 1]
    return torch.stack(
        (
            rel.amax(1),
            -rel.amin(1),
            still / 20,
            slow / 20,
            rel[row, still],
            rel[row, slow],
            rel[:, 20],
            rel[:, 5],
            speed[:, :21].amax(1),
            speed[:, :6].mean(1),
            up[:, 0] - up[:, 5],
            up[:, 0] - up[:, 20],
        ),
        1,
    )


def context(h: Tensor, ids: list[str], hop: int) -> Tensor:
    """Integrate up velocity over at most sixteen seconds, isolated by segment."""
    if (
        hop not in (1, 20)
        or not ids
        or h.shape != (len(ids), 21, 3)
        or not h.is_floating_point()
        or not h.isfinite().all()
    ):
        raise ValueError("Bad flight prefixes")
    result = h.new_empty((len(h), STATE))
    for a, z in segments(ids):
        if not torch.equal(h[a : z - 1, hop:], h[a + 1 : z, :-hop]):
            raise ValueError("Discontinuous history")
        v = torch.cat((h[a, :-hop], h[a:z, -hop:].reshape(-1, 3)))
        y = v[:, 1].double()
        height = F.pad(((y[:-1] + y[1:]) * 0.025).cumsum(0), (1, 0))
        ticks = torch.arange(20, len(v), hop, device=h.device)
        for i, b in enumerate(ticks.split(512)):
            start = a + 512 * i
            result[start : start + len(b)] = _state(v, height, b)
    return result


def cluster_weights(active: Tensor, ids: list[str], hop: int) -> tuple[Tensor, int]:
    """Distribute a bounded extra two seconds of loss across each climb start."""
    if hop not in (1, 20) or active.dtype != torch.bool or active.shape != (len(ids),):
        raise ValueError("Bad event mask or clock")
    weights = torch.ones(len(ids), device=active.device)
    n = 0
    for a, z in segments(ids):
        hits = active[a:z].nonzero().flatten() + a
        if not len(hits):
            continue
        starts = (hits.diff() * hop > 20).nonzero().flatten() + 1
        for group in torch.tensor_split(hits, starts.cpu()):
            weights[group] += min(8.0, 40 / (hop * len(group)))
            n += 1
    return weights, n


def supplement(h: Tensor, ids: list[str], hop: int) -> Tensor:
    return torch.cat((retrieval(h, ids, hop).flatten(1), context(h, ids, hop)), 1)


def inputs(x: Tensor, prior: Tensor) -> Tensor:
    base, neighbors, state = x.split([BASE, SPATIAL - BASE, STATE], 1)
    memory = select_memory(neighbors.reshape(-1, 7, 2, WIDTH), "spatial")
    return torch.cat(
        (signals(base, prior), memory.asinh(), state.asinh()[:, None].expand(-1, 7, -1)), -1
    )


class Lift(Revisit):
    def __init__(self) -> None:
        super().__init__("spatial")
        last = nn.Linear(48, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.lift = nn.Sequential(
            nn.Linear(106 + WIDTH + STATE, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            last,
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        prior, q, k, z = super().estimate(x[:, :SPATIAL], expert)
        endpoint = prior[:, -1] + self.lift(inputs(x, prior)).squeeze(-1)
        return torch.cat((prior[:, :3], endpoint[:, None]), 1), q, k, z
