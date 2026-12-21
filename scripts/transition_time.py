"""Learn first direction change time separately from the final motion class."""

from __future__ import annotations
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics, start
from .flight_recall import report
from .motion_experts import SEED, features, route
from .path_history import history
from .sequence_flight import adapt, context
from .train_flight import directions

NONE = 10
WIDTH = 224


class Target(NamedTuple):
    when: Tensor
    first: Tensor
    end: Tensor
    dv: Tensor


def labels(v: Tensor) -> Target:
    """Supervision only, preserve short departures even when the aircraft returns."""
    if v.shape[1:] != (21, 3) or not v.isfinite().all():
        raise ValueError("Expected 20 future velocity samples plus the current one")
    path = directions(v.flatten(0, 1)).view(-1, 21)
    changed = path[:, 1:] != path[:, :1]
    index = changed.long().argmax(1)
    when = torch.where(changed.any(1), index // 2, NONE)
    first = path.gather(1, index[:, None] + 1).squeeze(1)
    return Target(when, first, path[:, -1], v[:, 5::5] - v[:, :1])


def marginal(when: Tensor, conditional: Tensor, now: Tensor) -> Tensor:
    """Sum out the latent departure time. Remaining in the same class is also a possible return."""
    if when.shape != (len(now), NONE + 1) or conditional.shape != (len(now), NONE, 7):
        raise ValueError("Bad transition shape")
    time = when.log_softmax(1)
    returning = time[:, :NONE, None] + conditional.log_softmax(2)
    never = time[:, NONE:].expand(-1, 7).masked_fill(~F.one_hot(now, 7).bool(), -torch.inf)
    return torch.logaddexp(never, returning.logsumexp(1))


class Forecast(NamedTuple):
    logp: Tensor
    when: Tensor
    end: Tensor
    first: Tensor
    dv: Tensor


class Timing(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(WIDTH, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(128, 96),
                nn.SiLU(),
                nn.Linear(96, 100),
            )
            for _ in range(2)
        )

    def forward(self, x: Tensor, ids: Tensor, now: Tensor) -> Forecast:
        if x.shape != (len(ids), WIDTH) or now.shape != ids.shape or ((ids != 0) & (ids != 1)).any():
            raise ValueError("Unexpected routing")
        hidden = x.new_empty(len(x), 100)
        for i, head in enumerate(self.experts):
            take = ids == i
            if take.any():
                hidden[take] = head(x[take])
        when, end, first, dv = hidden.split((11, 70, 7, 12), 1)
        end = end.view(-1, 10, 7)
        return Forecast(marginal(when, end, now), when, end, first, dv.view(-1, 4, 3))


def timed_loss(out: Forecast, y: Target, timed: bool) -> Tensor:
    loss = F.nll_loss(out.logp, y.end) + 0.15 * F.smooth_l1_loss(out.dv, y.dv, beta=0.2)
    if not timed:
        return loss
    hit = y.when != NONE
    # The no-change branch already places all mass on the current direction.
    idx = torch.arange(len(hit))
    end = out.end.log_softmax(2)[idx, y.when.clamp_max(NONE - 1), y.end]
    joint = F.cross_entropy(out.when, y.when) - (end * hit).mean()
    local = (F.cross_entropy(out.first, y.first, reduction="none") * hit).mean()
    return loss + 0.4 * joint + 0.2 * local


class Signals(NamedTuple):
    x: Tensor
    ids: Tensor
    now: Tensor
    velocity: Tensor


@torch.no_grad()
def observe(bank: Bank, net: Dynamics, stride: int) -> Signals:
    # Context construction receives a bank with the entire forecast interval removed.
    h = bank.series[:, :21, :6]
    if h.shape != (len(bank.flights), 21, 6) or not h.isfinite().all():
        raise ValueError("Incomplete motion history")
    prior = start(net, Bank(h, h.new_empty(0), bank.flights))
    v = h[:, -1, :3]
    return Signals(
        torch.cat([features(h), history(h[:, :, :3], bank.flights, stride), prior], 1),
        route(h),
        directions(v),
        v,
    )


def examples(b: Bank, net: Dynamics, stride: int) -> tuple[Tensor, ...]:
    a = observe(b, net, stride)
    return (*a[:3], *labels(b.series[:, 20:, :3]))


def train(groups: list[tuple[Tensor, ...]], dev: list[tuple[Tensor, ...]], timed: bool) -> Timing:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = Timing()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * 48)
    arm = "timing" if timed else "control"
    report(
        epoch=0,
        seed=SEED,
        arm=arm,
        train=sum(len(t[0]) for t in groups),
        validation=sum(len(t[0]) for t in dev),
    )
    for epoch in range(1, 25):
        model.train()
        for _ in range(48):
            ids = [torch.randint(len(t[0]), (64,), generator=gen) for t in groups]
            x, m, now, *targets = [
                torch.cat([t[k][i] for t, i in zip(groups, ids, strict=True)]) for k in range(7)
            ]
            opt.zero_grad(set_to_none=True)
            cost = timed_loss(model(x, m, now), Target(*targets), timed)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
        model.eval()
        with torch.no_grad():
            values = [summary(b[5], b[2], model(b[0], b[1], b[2]).logp.argmax(1)) for b in dev]
            report(
                epoch=epoch,
                epochs=24,
                arm=arm,
                one_second=sum(s["accuracy"] for s in values) / len(dev),
                macro=sum(s["macroRecall"] for s in values) / len(dev),
            )
    return model


@torch.no_grad()
def replay(net: Timing, signals: Signals, flights: list[str]) -> tuple[Tensor, Forecast]:
    """Adaptive correction receives the current observed class at each tick, never future targets."""
    x, ids, now, v = signals
    if len(x) != len(flights) or not torch.equal(directions(v), now):
        raise ValueError("Incomplete observations")
    p = net(x, ids, now)
    return correct(p.logp, v, flights), p


def correct(logp: Tensor, v: Tensor, flights: list[str]) -> Tensor:
    """Replay completed observations separately for each contiguous segment."""
    if len(logp) != len(flights) or v.shape != (len(flights), 3):
        raise ValueError("Unpaired observations")
    now = directions(v)
    online = torch.empty_like(logp)
    for key in sorted(set(flights)):
        idx = torch.tensor([i for i, k in enumerate(flights) if k == key])
        if not (idx.diff() == 1).all():
            raise ValueError("Interrupted session")
        z = context(v[idx], logp[idx], v.new_zeros(len(idx), 7, 1))
        # adapt with lag one consumes labels 0..n-2. The padded last entry is never read.
        previous = F.pad(now[idx][1:], (0, 1))
        scores, n = adapt(logp[idx], z, previous, 1)
        if n != len(idx) - 1:
            raise ValueError("Matured feedback count changed")
        online[idx] = scores
    return online
