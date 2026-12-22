"""Separate a turn from a similar approach that continued in the original direction."""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F
from .flight_update import segments


def match_pairs(
    x: Tensor, current: Tensor, end: Tensor, expert: Tensor, flights: list[str], stride: int
) -> Tensor:
    """Offline only. Match within flights and keep the two 2 s windows disjoint."""
    if (
        stride not in (1, 20)
        or x.shape != (len(flights), 174)
        or any(k.shape != (len(x),) for k in (current, end, expert))
    ):
        raise ValueError("Invalid stream or stride")
    measured = x[:, :110].reshape(-1, 11, 10)
    hist = torch.cat([measured[:, :, :3], measured[:, :, 7:]], 2).flatten(1)
    if not hist.isfinite().all():
        raise ValueError("Invalid approach")
    pairs = []
    for a, b in segments(flights):
        delta = current[a:b] != end[a:b]
        bucket = current[a:b] * 2 + expert[a:b]
        for k in bucket.unique():
            hit = torch.where((bucket == k) & delta)[0] + a
            steady = torch.where((bucket == k) & ~delta)[0] + a
            if not len(steady) or not len(hit):
                continue
            for idx in hit.split(128):
                dist = torch.cdist(hist[idx], hist[steady])
                dist.masked_fill_((idx[:, None] - steady).abs() < 3 * stride, torch.inf)
                value, which = dist.min(1)
                ok = value.isfinite()
                pairs.append(torch.stack([idx[ok], steady[which[ok]]], 1))
    return torch.cat(pairs) if pairs else torch.empty((0, 2), dtype=torch.long)


def preference(logits: Tensor, targets: Tensor) -> Tensor:
    if (
        logits.shape != (len(targets), 2, 7)
        or targets.shape != (len(logits), 2)
        or not len(targets)
        or (targets[:, 0] == targets[:, 1]).any()
    ):
        raise ValueError("Expected changed and steady targets with distinct directions")
    # Compare log odds of the change against staying in the common starting direction.
    values = logits.gather(2, targets[:, None].expand(-1, 2, -1))
    odds = values[:, :, 0] - values[:, :, 1]
    return odds[:, 0] - odds[:, 1]


def pair_loss(logits: Tensor, targets: Tensor, mode: str) -> Tensor:
    if mode == "matched":
        return F.softplus(-preference(logits, targets)).mean()
    if mode == "point":
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    if mode == "baseline":
        return logits.new_zeros(())
    raise ValueError("Unknown training condition")
