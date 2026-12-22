"""Predict a probability distribution over trajectories in the aircraft's travel frame."""

from __future__ import annotations
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics, start
from .flight_recall import report
from .motion_experts import SEED, features, route
from .train_flight import directions

PATHS = 8


def frame(v: Tensor, align: bool) -> Tensor:
    if v.shape[1:] != (21, 3) or not v.isfinite().all():
        raise ValueError("Expected 21 measured velocities")
    base = torch.eye(3, device=v.device, dtype=v.dtype).expand(len(v), 3, 3).clone()
    if not align:
        return base
    along = v[:, -5:, [0, 2]].mean(1)
    norm = along.norm(dim=1)
    keep = norm > 0.03
    c, s = (along[keep] / norm[keep, None]).unbind(1)
    base[keep, 0, 0] = c
    base[keep, 2, 0] = s
    base[keep, 0, 2] = -s
    base[keep, 2, 2] = c
    return base


class Inputs(NamedTuple):
    x: Tensor
    ids: Tensor
    now: Tensor
    rotation: Tensor


@torch.no_grad()
def encode(b: Bank, net: Dynamics, align: bool) -> Inputs:
    h = b.series[:, :21]
    if h.shape != (len(b.flights), 21, 6) or not h.isfinite().all():
        raise ValueError("Incomplete measured prefix")
    v = h[:, :, :3]
    r = frame(v, align)
    local = torch.cat([v @ r, h[:, :, 3:] @ r], 2)
    z = start(net, Bank(local, h.new_empty(0), b.flights))
    return Inputs(torch.cat([features(local), z], 1), route(h), v[:, -1], r)


class Predictions(NamedTuple):
    paths: Tensor
    weights: Tensor
    logp: Tensor


def probabilities(paths: Tensor, logits: Tensor) -> Tensor:
    """Turn physical velocities into smooth seven-way scores before marginalizing."""
    signed = torch.stack((paths, -paths), -1).flatten(-2)
    scores = torch.cat([torch.full_like(signed[..., :1], 0.25), signed], -1)
    temp = 0.035 + 0.035 * paths.norm(dim=-1, keepdim=True)
    return torch.logsumexp((scores / temp).log_softmax(-1) + logits.log_softmax(1)[:, :, None, None], 1)


class Mixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(174, 160),
                nn.LayerNorm(160),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(160, 128),
                nn.SiLU(),
                nn.Linear(128, PATHS * 13),
            )
            for _ in range(2)
        )

    def forward(self, x: Tensor, ids: Tensor, now: Tensor, rotation: Tensor) -> Predictions:
        if ids.shape != (len(x),) or ((ids < 0) | (ids > 1)).any() or ids.dtype != torch.long:
            raise ValueError("Invalid speed group")
        output = x.new_empty(len(x), PATHS * 13)
        for i, head in enumerate(self.experts):
            active = ids == i
            if active.any():
                output[active] = head(x[active])
        logits, delta = output.view(len(x), PATHS, 13).split((1, 12), 2)
        logits = logits[:, :, 0]
        step = delta.view(len(x), PATHS, 4, 3) @ rotation[:, None].transpose(-1, -2)
        scale = 0.3 + 0.16 * now.norm(dim=1)
        paths = now[:, None, None] + scale[:, None, None, None] * step.cumsum(2)
        return Predictions(paths, logits, probabilities(paths, logits))


def objective(pred: Predictions, now: Tensor, target: Tensor) -> Tensor:
    width = 0.14 + 0.12 * now.norm(dim=1)
    distance = (pred.paths - target[:, None]).norm(dim=-1) / width[:, None, None]
    cost = F.smooth_l1_loss(distance, torch.zeros_like(distance), reduction="none").mean(2)
    path = -torch.logsumexp(pred.weights.log_softmax(1) - cost, 1).mean()
    y = directions(target.flatten(0, 1))
    ce = F.nll_loss(pred.logp.flatten(0, 1), y, reduction="none").view(-1, 4)
    return ((ce.sum(1) + ce[:, -1]) / 5).mean() + 0.35 * path


def batch(b: Bank, net: Dynamics, align: bool) -> tuple[Tensor, ...]:
    return (*encode(b, net, align), b.series[:, 25::5, :3])


def fit(groups: list[tuple[Tensor, ...]], dev: list[tuple[Tensor, ...]], label: str) -> Mixture:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = Mixture()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * 48)
    report(
        epoch=0,
        seed=SEED,
        arm=label,
        train=sum(len(t[0]) for t in groups),
        validation=sum(len(t[0]) for t in dev),
    )
    for epoch in range(1, 25):
        model.train()
        for _ in range(48):
            indices = [torch.randint(len(t[0]), (64,), generator=gen) for t in groups]
            x, m, v, r, y = [
                torch.cat([t[k][i] for t, i in zip(groups, indices, strict=True)]) for k in range(5)
            ]
            opt.zero_grad(set_to_none=True)
            cost = objective(model(x, m, v, r), v, y)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
        model.eval()
        with torch.no_grad():
            scores = [
                summary(directions(y[:, -1]), directions(v), model(x, m, v, r).logp[:, -1].argmax(1))
                for x, m, v, r, y in dev
            ]
            report(
                epoch=epoch,
                epochs=24,
                arm=label,
                one_second=sum(s["accuracy"] for s in scores) / len(scores),
                macro=sum(s["macroRecall"] for s in scores) / len(scores),
            )
    return model
