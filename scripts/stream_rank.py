"""Use the observed prefix of each older forecast to score overlapping paths."""

from __future__ import annotations
from itertools import groupby
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics
from .flight_recall import report
from .motion_experts import SEED
from .train_flight import directions
from .velocity_mixture import Mixture, encode, probabilities

AGES = (1, 2, 3)


def folds(names: list[str]) -> Tensor:
    ids = [k.partition("/")[0] for k in names]
    unique = sorted(set(ids))
    if len(unique) < 4 or "" in unique:
        raise ValueError("Require at least four independent training flights")
    fold = {k: i % 4 for i, k in enumerate(unique)}
    return torch.tensor([fold[k] for k in ids])


def context_windows(bank: Bank, stride: int) -> tuple[Tensor, Tensor]:
    """Rebuild measured prefixes at 250 ms offsets. Reject interleaved or broken clocks."""
    h = bank.series[:, :21]
    if (
        not bank.flights
        or h.shape != (len(bank.flights), 21, 6)
        or stride not in (1, 20)
        or not h.isfinite().all()
    ):
        raise ValueError("Invalid measured histories")
    seen: set[str] = set()
    pos = 0
    windows = []
    masks = []
    for name, records in groupby(bank.flights):
        if name in seen:
            raise ValueError("Interleaved flight")
        seen.add(name)
        count = len(list(records))
        part = h[pos : pos + count]
        if not torch.equal(part[1:, : 21 - stride], part[:-1, stride:]):
            raise ValueError("Inconsistent prefix clock")
        raw = torch.cat([part[0], part[1:, -stride:].reshape(-1, 6)])
        offsets = torch.arange(count)[:, None] * stride - 5 * torch.arange(4)[None]
        windows.append(raw[offsets[:, :, None].clamp_min(0) + torch.arange(21)])
        masks.append(offsets[:, 1:] >= 0)
        pos += count
    return torch.cat(windows), torch.cat(masks)


def energy(delta: Tensor, width: Tensor) -> Tensor:
    d = delta.norm(dim=-1) / width
    return F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none").mean(-1)


def overlap(paths: Tensor, logits: Tensor, h: Tensor, valid: Tensor) -> Tensor:
    """Compare the old and new futures in world coordinates, integrating over old path IDs."""
    if (
        paths.shape != (len(h), 4, 8, 4, 3)
        or logits.shape != paths.shape[:3]
        or h.shape[1:] != (21, 6)
        or valid.shape != (len(h), 3)
    ):
        raise ValueError("Expected four clocks and eight paths")
    width = 0.14 + 0.12 * h[:, -1, :3].norm(dim=1)
    terms = []
    for k in AGES:
        old = paths[:, k]
        measured = h[:, 25 - 5 * k : 21 : 5, :3]
        err = energy(old[:, :, :k] - measured[:, None], width[:, None, None])
        prior = logits[:, k].log_softmax(1)
        post = (prior - err).log_softmax(1)
        cost = energy(paths[:, 0, :, None, : 4 - k] - old[:, None, :, k:], width[:, None, None, None])
        matched = (post[:, None] - cost).logsumexp(2)
        raw = (prior[:, None] - cost).logsumexp(2)
        ok = valid[:, k - 1, None].expand_as(raw)
        terms.extend([matched.masked_fill(~ok, 0), (matched - raw).masked_fill(~ok, 0), ok.float()])
    return torch.stack(terms, 2)


class Proposals(NamedTuple):
    x: Tensor
    paths: Tensor
    logits: Tensor
    now: Tensor


@torch.no_grad()
def propose(bank: Bank, net: Dynamics, gen: Mixture, stride: int) -> Proposals:
    windows, valid = context_windows(bank, stride)
    parts = []
    for block, mask in zip(windows.split(512), valid.split(512), strict=True):
        n = len(block)
        flat = block.flatten(0, 1)
        inp = encode(Bank(flat, flat.new_empty(0), [""] * len(flat)), net, True)
        pred = gen(*inp)
        paths = pred.paths.reshape(n, 4, 8, 4, 3)
        logits = pred.weights.reshape(n, 4, 8)
        h = block[:, 0]
        v = h[:, -1, :3]
        r = inp.rotation[::4]
        future = paths[:, 0]
        delta = ((future - v[:, None, None]) @ r[:, None]).flatten(2)
        kinematics = torch.cat([v, v - h[:, -6, :3], h[:, -1, 3:] * 3], 1).view(n, 3, 3) @ r
        feats = torch.cat(
            [
                delta.asinh(),
                future.norm(dim=3).asinh(),
                future[:, :, :, 1].asinh(),
                kinematics.flatten(1)[:, None].expand(-1, 8, -1).asinh(),
                logits[:, 0].log_softmax(1)[:, :, None].clamp_min(-20),
                inp.ids[::4, None, None].expand(-1, 8, 1).float(),
                overlap(paths, logits, h, mask),
            ],
            2,
        )
        parts.append(Proposals(feats, future, logits[:, 0], v))
    return Proposals(*(torch.cat(t) for t in zip(*parts, strict=True)))


class Ranker(nn.Module):
    def __init__(self, stream: bool) -> None:
        super().__init__()
        self.stream = stream
        self.scorer = nn.Sequential(
            nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1:] != (8, 40) or not x.isfinite().all():
            raise ValueError("Invalid path descriptors")
        if not self.stream:
            x = F.pad(x[:, :, :-9], (0, 9))
        result: Tensor = self.scorer(x)
        return result.squeeze(2).clamp(-5, 5)


class Sample(NamedTuple):
    x: Tensor
    logits: Tensor
    classes: Tensor
    soft: Tensor
    now: Tensor
    y: Tensor


def sample(p: Proposals, b: Bank) -> Sample:
    future = b.series[:, 25::5, :3]
    width = 0.14 + 0.12 * p.now.norm(dim=1)
    cost = energy(p.paths - future[:, None], width[:, None, None])
    # Pass each path as a single possibility to obtain its direction log probabilities.
    cls = probabilities(p.paths[:, :, -1].reshape(-1, 1, 1, 3), p.x.new_zeros(len(p.x) * 8, 1))
    return Sample(
        p.x,
        p.logits,
        cls.view(-1, 8, 7),
        (-cost).softmax(1),
        directions(p.now),
        directions(future[:, -1]),
    )


def scores(net: Ranker, b: Sample) -> tuple[Tensor, Tensor]:
    w = (net(b.x) + b.logits).log_softmax(1)
    return (w[:, :, None] + b.classes).logsumexp(1), w


def fit(groups: list[Sample], dev: list[Sample], stream: bool) -> Ranker:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = Ranker(stream)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * 48)
    arm = "stream" if stream else "control"
    report(
        epoch=0,
        seed=SEED,
        arm=arm,
        train=sum(len(t.x) for t in groups),
        validation=sum(len(t.x) for t in dev),
    )
    for epoch in range(1, 25):
        net.train()
        for _ in range(48):
            indices = [torch.randint(len(t.x), (64,), generator=gen) for t in groups]
            b = Sample(
                *(torch.cat([t[k][i] for t, i in zip(groups, indices, strict=True)]) for k in range(6))
            )
            opt.zero_grad(set_to_none=True)
            pred, w = scores(net, b)
            loss = F.nll_loss(pred, b.y) - 0.2 * (b.soft * w).sum(1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
        net.eval()
        with torch.no_grad():
            values = [summary(t.y, t.now, scores(net, t)[0].argmax(1)) for t in dev]
            report(
                epoch=epoch,
                epochs=24,
                arm=arm,
                one_second=sum(s["accuracy"] for s in values) / len(dev),
                macro=sum(s["macroRecall"] for s in values) / len(dev),
            )
    return net
