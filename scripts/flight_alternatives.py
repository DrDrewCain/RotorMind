"""Rank alternative directions without changing the fixed probability of staying."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .compass_flight import Compass
from .flight_context import projected
from .train_flight import directions


def current_mask(logits: Tensor, now: Tensor) -> Tensor:
    if (
        logits.shape != (len(logits), 4, 7)
        or now.shape != (len(logits),)
        or now.dtype != torch.long
        or not ((now >= 0) & (now < 7)).all()
        or not logits.isfinite().all()
    ):
        raise ValueError("Expected seven scores for each step and one current direction")
    return F.one_hot(now, 7).bool()[:, None]


def redistribute(base: Tensor, delta: Tensor, now: Tensor) -> Tensor:
    mask = current_mask(base, now)
    if delta.shape != base.shape or not delta.isfinite().all():
        raise ValueError("Expected finite, aligned adjustments")
    old = base.masked_fill(mask, -torch.inf)
    new = old + delta
    shift = old.logsumexp(-1, keepdim=True) - new.logsumexp(-1, keepdim=True)
    return torch.where(mask, base, new + shift)


def alternative_cost(logits: Tensor, now: Tensor, truth: Tensor) -> Tensor:
    mask = current_mask(logits, now)
    if (
        truth.shape != logits.shape[:2]
        or truth.dtype != torch.long
        or not ((truth >= 0) & (truth < 7)).all()
    ):
        raise ValueError("Expected aligned four-step direction targets")
    changed = truth != now[:, None]
    if not changed.any():
        return logits.sum() * 0
    scores = logits.masked_fill(mask, -torch.inf)[changed]
    errors = F.cross_entropy(scores, truth[changed], reduction="none")
    weights = logits.new_tensor([1.0, 1.0, 1.0, 2.0]).expand_as(truth)[changed]
    return (weights * errors).sum() / weights.sum()


def evidence(x: Tensor, base: Tensor) -> Tensor:
    views = projected(x[:, :110].reshape(-1, 11, 10))
    return torch.cat([views, base.transpose(1, 2).log_softmax(1)], 2)


def ranker() -> nn.Sequential:
    output = nn.Linear(48, 4)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(nn.Linear(62, 48), nn.SiLU(), output)


class Alternatives(Compass):
    def __init__(self) -> None:
        super().__init__(True)
        self.rank = ranker()

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        base, q, k, z = super().estimate(x, expert)
        correction = self.rank(evidence(x, base)).transpose(1, 2)
        now = directions(x[:, 174:177])
        return redistribute(base, correction, now), q, k, z
