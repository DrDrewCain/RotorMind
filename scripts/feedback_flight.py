"""Recurrent corrections to the frozen, velocity-only JEPA at four ticks a second."""

from __future__ import annotations
from copy import deepcopy
from typing import NamedTuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .axis_flight import AxisForecast, views
from .diagnose_recorded import summary
from .flight_recall import report
from .stereo_flight import AXES
from .train_flight import directions, routes

SEED = 4867
EPOCHS = 20
RATE = 4
ARMS = ("motion", "feedback")


class Batch(NamedTuple):
    features: Tensor
    prior: Tensor
    velocity: Tensor
    target: Tensor


def completed(prior: Tensor, measured: Tensor) -> Tensor:
    """Compare with the measurement available now, never with the target array."""
    if prior.shape != (len(measured), RATE, 7) or measured.ndim != 1:
        raise ValueError("Expected one direction per quarter-second origin")
    result = prior.new_zeros(len(prior), 7, 3)
    obs = measured[RATE:]
    logp = prior[:-RATE, -1].log_softmax(-1)
    result[RATE:, :, 0] = F.one_hot(obs, 7) - logp.exp()
    result[RATE:, :, 1] = logp.gather(1, obs[:, None])
    result[RATE:, :, 2] = 1
    return result


@torch.no_grad()
def build(w: Tensor, net: AxisForecast) -> Batch:
    if w.ndim != 4 or w.shape[1:] != (5, 9, 3) or not len(w) or net.training:
        raise ValueError("Expected contiguous windows and a frozen forecaster")
    v = w[:, 0]
    prior = torch.cat([net(part, 4) for part in v.split(256)])
    velocity = v[:, -1].clone()
    features = torch.cat(
        [
            views(v),
            prior.transpose(1, 2).asinh(),
            prior.softmax(2).transpose(1, 2),
            completed(prior, directions(velocity)),
        ],
        2,
    )
    return Batch(features, prior, velocity, w[:, 1:, -1].clone())


def concatenate(seqs: list[Batch]) -> Batch:
    return Batch(*(torch.cat(items) for items in zip(*seqs, strict=True)))


def merge(seqs: list[Batch]) -> tuple[Batch, Tensor]:
    lengths = torch.tensor([len(s.velocity) for s in seqs])
    if not len(lengths) or (lengths < 1).any():
        raise ValueError("Empty training segment")
    return concatenate(seqs), lengths.cumsum(0).repeat_interleave(lengths)


def gather(packed: tuple[Batch, Tensor], starts: Tensor, width: int) -> tuple[Batch, Tensor]:
    seq, ends = packed
    if width < 1 or starts.ndim != 1 or ((starts < 0) | (starts >= len(ends))).any():
        raise ValueError("Invalid training block")
    idx = starts[:, None] + torch.arange(width)
    stop = ends[starts, None]
    safe = torch.minimum(idx, stop - 1)
    return Batch(*(x[safe] for x in seq)), idx < stop


class FeedbackReadout(nn.Module):
    def __init__(self, feedback: bool):
        super().__init__()
        self.feedback = feedback
        self.project = nn.Sequential(nn.Linear(67, 40), nn.SiLU(), nn.Dropout(0.15))
        self.gru = nn.GRU(40, 40, batch_first=True)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 8)) for _ in range(2)]
        )

    def forward(
        self, features: Tensor, prior: Tensor, velocity: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not self.feedback:
            features = F.pad(features[..., :-3], (0, 3))
        b, t = features.shape[:2]
        h = self.project(features).transpose(1, 2).flatten(0, 1)
        states, _ = self.gru(h)
        z = states.reshape(b, 7, t, 40).transpose(1, 2)
        pooled = torch.cat([z, z.amax(2, keepdim=True).expand_as(z)], 3).flatten(0, 1)
        out = pooled.new_empty(b * t, 7, 8)
        for expert, ids in zip(self.experts, routes(velocity.flatten(0, 1)), strict=True):
            if len(ids):
                out[ids] = expert(pooled[ids])
        correction, speed = out.reshape(b, t, 7, 8).transpose(2, 3).chunk(2, dim=2)
        return prior + correction, speed, z


@torch.no_grad()
def infer(model: FeedbackReadout, seq: Batch) -> tuple[Tensor, Tensor]:
    values, _, z = model(seq.features[None], seq.prior[None], seq.velocity[None])
    return values[0, ::RATE, -1], z[0, ::RATE]


@torch.no_grad()
def development(model: FeedbackReadout, tracks: list[Batch]) -> list[float]:
    logits = torch.cat([infer(model, seq)[0] for seq in tracks])
    v = torch.cat([s.velocity[::RATE] for s in tracks])
    y = torch.cat([s.target[::RATE, -1] for s in tracks])
    m = summary(directions(y), directions(v), logits.argmax(1))
    c = m["changed"]
    return [m["accuracy"], m["macroRecall"], c["correct"] / c["n"]]


def fit(
    groups: list[tuple[Batch, Tensor]], valid: list[list[Batch]], arm: str
) -> tuple[FeedbackReadout, int]:
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = FeedbackReadout(arm == "feedback")
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * 48)
    best = -1.0
    epoch = 0
    weights = torch.tensor([1.0, 1.0, 1.0, 1.8, 1.8, 1.0, 1.0])
    axes = torch.as_tensor(AXES, dtype=torch.float32)
    report(
        epoch=0,
        arm=arm,
        seed=SEED,
        train=sum(len(g[1]) for g in groups),
        validation=sum(len(s.velocity[::RATE]) for g in valid for s in g),
    )
    for step in range(1, EPOCHS + 1):
        model.train()
        for _ in range(48):
            blocks = [gather(g, torch.randint(len(g[1]), (2,), generator=rng), 48) for g in groups]
            x = concatenate([b for b, _ in blocks])
            mask = torch.cat([m for _, m in blocks])
            logits, speed, _ = model(x.features, x.prior, x.velocity)
            target = x.target[mask].flatten(0, 1)
            loss = F.cross_entropy(logits[mask].flatten(0, 1), directions(target), weight=weights)
            loss = loss + 0.25 * F.smooth_l1_loss(
                speed[mask].flatten(0, 1), (target @ axes.T).asinh(), beta=0.2
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        model.eval()
        values = [development(model, g) for g in valid]
        accuracy, macro, changes = [sum(v) / len(v) for v in zip(*values, strict=True)]
        report(
            epoch=step,
            epochs=EPOCHS,
            arm=arm,
            one_second=accuracy,
            macro=macro,
            changes=changes,
            by_source=values,
        )
        score = accuracy + 0.25 * (macro + changes)
        if score > best:
            chosen = deepcopy(model)
            epoch, best = step, score
    report(selected=epoch, arm=arm)
    return chosen, epoch
