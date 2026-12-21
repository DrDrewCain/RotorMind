"""Order-sensitive route-free readouts for the four-stage motion JEPA."""

from __future__ import annotations

from copy import deepcopy
from typing import Callable, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .axis_flight import AxisForecast, HZ, OFFSETS as REFERENCE
from .diagnose_recorded import summary
from .flight_recall import report
from .stereo_flight import AXES
from .train_flight import directions

OFFSETS = list(range(-240, -20, 5)) + list(range(-20, 1))
PRIOR = [OFFSETS.index(i) for i in REFERENCE]
SEED = 1829
ARMS = ("short", "long")
Window = tuple[Tensor, Tensor, Tensor]


def sample(v: Tensor, issue: Tensor, *, step: int = 1, delay: int = 0) -> Window:
    """Preserve every initial decision and mask history before the first sample."""
    if (
        v.ndim != 2
        or v.size(1) != 3
        or not v.isfinite().all()
        or step not in (1, 10)
        or delay not in (0, 1)
        or issue.ndim != 1
        or issue.dtype != torch.long
        or issue.numel() == 0
        or issue.min() < HZ * step
        or issue.max() + step * (HZ + delay) >= len(v)
        or (issue.diff() <= 0).any()
    ):
        raise ValueError("Invalid timing or measurement")
    idx = issue[:, None] + torch.tensor(OFFSETS) * step
    future = issue[:, None] + (torch.arange(5, 21, 5) + delay) * step
    valid = idx >= 0
    history = v[idx.clamp_min(0)].masked_fill(~valid[:, :, None], 0)
    return history, valid, v[future]


def regular(v: Tensor, stride: int, delay: int) -> Window:
    if stride not in (1, HZ):
        raise ValueError("Unexpected cadence")
    return sample(v, torch.arange(HZ, len(v) - HZ - delay, stride), delay=delay)


def irregular(t: np.ndarray, xyz: np.ndarray) -> Window:
    """Same trailing velocity and native timestamps as the UAM-FD first replay."""
    from .swarm_field import NS, samples

    checked, _ = samples(t, xyz)
    velocity = (xyz[2:] - xyz[:-2]) / ((t[2:] - t[:-2])[:, None] / NS)
    issue = np.arange(t[2] + NS, t[-1] - NS + 1, NS)
    times = issue[:, None] + np.array(OFFSETS) * (NS // HZ)
    idx = np.searchsorted(t[2:], times, side="right") - 1
    history = torch.as_tensor(velocity[idx.clip(min=0)], dtype=torch.float32)
    valid = torch.from_numpy(idx >= 0)
    history.masked_fill_(~valid[:, :, None], 0)
    if not torch.equal(history[:, PRIOR], checked[:, 0]):
        raise ValueError("Irregular clock changed")
    return history, valid, checked[:, 1:, -1]


class Batch(NamedTuple):
    history: Tensor
    valid: Tensor
    target: Tensor
    logits: Tensor

    def take(self, i: Tensor | slice) -> Batch:
        return Batch(self.history[i], self.valid[i], self.target[i], self.logits[i])


@torch.no_grad()
def prepare(group: list[Window], base: AxisForecast) -> Batch:
    h, v, y = [torch.cat(t) for t in zip(*group, strict=True)]
    scores = torch.cat([base(x[:, PRIOR], 4) for x in h.split(256)])
    return Batch(h, v, y, scores)


def features(history: Tensor, valid: Tensor, long: bool) -> Tensor:
    """Each option sees the same projections, velocity differences and ordering."""
    present = valid if long else valid & (torch.tensor(OFFSETS) >= -HZ)
    v = history.masked_fill(~present.unsqueeze(2), 0)
    speed = v.norm(dim=2)
    signed = (v @ v.new_tensor(AXES).T).transpose(1, 2)
    peak = v.abs().amax(2)
    margin = signed - peak.unsqueeze(1)
    margin[:, 0] = (0.25 - peak) * present
    # Short-history control must not get a derivative spanning the masked boundary.
    diff = signed.diff(dim=2) * present[:, None, :-1] * present[:, None, 1:]
    local = torch.cat([signed.asinh(), margin.asinh(), (3 * diff).asinh()], dim=2)
    shared = torch.cat([speed.asinh(), v[:, :, 1].asinh(), present.float()], dim=1)
    kind = v.new_tensor([[1, 0], [0, 0], [0, 0], [0, 1], [0, -1], [0, 0], [0, 0]])
    return torch.cat([local, shared[:, None].expand(-1, 7, -1), kind.expand(len(v), -1, -1)], dim=2)


class SequenceReadout(nn.Module):
    def __init__(self, long: bool, *, width: int = 6 * len(OFFSETS) + 1) -> None:
        super().__init__()
        self.long = long
        self.encoder = nn.Sequential(
            nn.Linear(width + 4, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.SiLU(),
        )
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 8))
            for _ in range(2)
        )

    def inputs(self, history: Tensor, valid: Tensor) -> Tensor:
        return features(history, valid, self.long)

    def forward(
        self, history: Tensor, valid: Tensor, prior: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        x = self.inputs(history, valid)
        z = self.encoder(torch.cat([x, prior.transpose(1, 2).asinh()], dim=2))
        pooled = torch.cat([z, z.amax(1, keepdim=True).expand_as(z)], 2)
        still = directions(history[:, -1]) == 0
        out = z.new_empty(len(z), 7, 8)
        for expert, mask in zip(self.experts, (still, ~still), strict=True):
            if mask.any():
                out[mask] = expert(pooled[mask])
        return prior + out[:, :, :4].transpose(1, 2), out[:, :, 4:].transpose(1, 2), z


def objective(model: SequenceReadout, b: Batch) -> Tensor:
    logits, predicted, _ = model(b.history, b.valid, b.logits)
    labels = directions(b.target.flatten(0, 1))
    ce = F.cross_entropy(
        logits.flatten(0, 1), labels, weight=logits.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1])
    )
    actual = (b.target @ b.target.new_tensor(AXES).T).asinh()
    return ce + 0.25 * F.smooth_l1_loss(predicted, actual, beta=0.2)


def context(velocity: Tensor, logits: Tensor, z: Tensor) -> Tensor:
    """Adapt a shared direction score and individual offsets with bounded inputs."""
    eye = torch.eye(7).expand(len(z), -1, -1)
    now = directions(velocity)
    active = F.one_hot(now, 7).float()
    moving = (now != 0).float()[:, None].expand_as(active)
    motion = torch.stack(
        [
            active,
            moving,
            (velocity @ velocity.new_tensor(AXES).T).tanh(),
            logits.softmax(1),
            (logits - logits.mean(1, keepdim=True)).tanh(),
        ],
        2,
    )
    return torch.cat([eye, motion, F.normalize(z, dim=2)], dim=2)


def correct_step(state: Tensor, prediction: Tensor, features: Tensor, label: Tensor) -> Tensor:
    gradient = prediction @ features - features[label]
    return 0.985 * state - 0.35 * gradient


def adapt(logits: Tensor, x: Tensor, y: Tensor, lag: int) -> tuple[Tensor, int]:
    """Online cross-entropy descent. Apply only a completed forecast's gradient once."""
    if (
        lag not in (1, 2)
        or y.ndim != 1
        or y.dtype != torch.long
        or not len(y)
        or ((y < 0) | (y >= 7)).any()
        or logits.shape != (len(y), 7)
        or x.ndim != 3
        or x.shape[:2] != logits.shape
        or not x.isfinite().all()
        or not logits.isfinite().all()
    ):
        raise ValueError("Invalid input or feedback delay")
    state = x.new_zeros(x.size(2))
    predictions: list[Tensor] = []
    updates = 0
    for t in range(len(y)):
        due = t - lag
        if due >= 0:
            state = correct_step(state, predictions[due], x[due], y[due])
            updates += 1
        correction = (x[t] @ state).clamp(-1.5, 1.5)
        predictions.append((logits[t] + correction).softmax(0))
    return torch.stack(predictions), updates


@torch.no_grad()
def validate(model: SequenceReadout, batch: Batch) -> dict:
    predictions: list[Tensor] = []
    for start in range(0, len(batch.history), 256):
        b = batch.take(slice(start, start + 256))
        scores = model(b.history, b.valid, b.logits)[0]
        predictions.append(scores[:, -1].argmax(1))
    return summary(
        directions(batch.target[:, -1]), directions(batch.history[:, -1]), torch.cat(predictions)
    )


def fit(
    groups: list[Batch], development: list[Batch], arm: str, *, epochs: int = 32, batches: int = 40
) -> tuple[SequenceReadout, int]:
    if arm not in ARMS or not development or not groups:
        raise ValueError("Missing recordings or unknown condition")
    return fit_readout(
        groups,
        development,
        arm,
        lambda: SequenceReadout(arm == "long"),
        epochs=epochs,
        batches=batches,
        per_group=24,
    )


def sweep_indices(size: int, steps: int, width: int, gen: torch.Generator) -> Tensor:
    """Shuffle each complete pass before drawing the next one."""
    if min(size, steps, width) < 1:
        raise ValueError("Empty training schedule")
    draws = steps * width
    cycles = (draws + size - 1) // size
    indices = torch.cat([torch.randperm(size, generator=gen) for _ in range(cycles)])
    return indices[:draws].view(steps, width)


def fit_readout(
    groups: list[Batch],
    development: list[Batch],
    arm: str,
    factory: Callable[[], SequenceReadout],
    *,
    epochs: int,
    batches: int,
    per_group: int,
    sweep: bool = False,
    terminal: bool = False,
) -> tuple[SequenceReadout, int]:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    plans = (
        [sweep_indices(len(g.target), epochs * batches, per_group, gen) for g in groups]
        if sweep
        else []
    )
    model = factory()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * batches)
    best, selected = -1.0, 0
    report(
        epoch=0,
        arm=arm,
        seed=SEED,
        train=sum(len(g.target) for g in groups),
        validation=sum(len(g.target) for g in development),
    )
    for epoch in range(1, epochs + 1):
        model.train()
        for step in range(batches):
            samples = [
                g.take(
                    plans[i][(epoch - 1) * batches + step]
                    if sweep
                    else torch.randint(len(g.target), (per_group,), generator=gen)
                )
                for i, g in enumerate(groups)
            ]
            merged = Batch(*(torch.cat(parts) for parts in zip(*samples, strict=True)))
            opt.zero_grad(set_to_none=True)
            objective(model, merged).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
        metrics = [validate(model.eval(), g) for g in development]
        accuracy = sum(m["accuracy"] for m in metrics) / len(metrics)
        macro = sum(m["macroRecall"] for m in metrics) / len(metrics)
        changed = sum(m["changed"]["correct"] / max(m["changed"]["n"], 1) for m in metrics) / len(
            metrics
        )
        score = accuracy + 0.25 * (macro + changed)
        report(
            epoch=epoch,
            epochs=epochs,
            arm=arm,
            one_second=accuracy,
            macro=macro,
            changes=changed,
            by_source=[m["accuracy"] for m in metrics],
        )
        retain = epoch == epochs if terminal else score > best
        if retain:
            best, selected, state = score, epoch, deepcopy(model.state_dict())
    if not selected:
        raise ValueError("No valid checkpoint")
    model.load_state_dict(state)
    report(selected=selected, arm=arm)
    return model.eval().requires_grad_(False), selected
