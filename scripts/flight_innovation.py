"""Filter quarter-second discrepancies between observed and forecast motion."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .diagnose_recorded import summary
from .flight_dynamics import Dynamics
from .flight_recall import report
from .flight_update import FEATURES, Learner, segments
from .inertial_stream import Windows, Stream, collect
from .instrument_motion import EPOCHS, STEPS, Signals, encode, loss
from .motion_experts import SEED
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-innovation.json"
WIDTH = 64
RATE = 0.55 / 4
DECAY = 0.94**0.25


def training_rows(ids: list[str], width: int = WIDTH) -> Tensor:
    if width <= 4:
        raise ValueError("Clips must include at least one completed update")
    offsets = torch.arange(width) * 5
    span = (width - 1) * 5
    groups = [
        torch.arange(a, b - span)[:, None] + offsets for a, b in segments(ids) if b - a > span
    ]
    if not groups:
        raise ValueError("No continuous clips")
    return torch.cat(groups)


def dense(g: Stream) -> tuple[Windows, Tensor, list[tuple[int, int]]]:
    """Join adjacent measured prefixes, excluding all target and motor data."""
    h = g.data.series[:, :21]
    s = g.data.sensor
    n = len(g.flights)
    if not n or h.shape != (n, 21, 6) or s.shape != (n, 20, 12):
        raise ValueError("Incomplete sensor windows")
    ranges = []
    base = 0
    anchors = []
    for a, b in segments(g.flights):
        if not torch.equal(h[a : b - 1, -1], h[a + 1 : b, 0]):
            raise ValueError("Non-contiguous motion prefix")
        anchors.append(base + 4 * torch.arange(b - a))
        end = base + 4 * (b - a - 1) + 1
        ranges.append((base, end))
        base = end
    keep = torch.cat(anchors)
    before = torch.where(keep.diff() == 4)[0]

    def unfold(values: Tensor) -> Tensor:
        length = values.size(1)
        extra = values.new_empty(base, length, values.size(-1))
        extra[keep] = values
        for k in (1, 2, 3):
            step = k * 5
            extra[keep[before] + k] = torch.cat(
                [values[before, step:], values[before + 1, length - 20 : length - 20 + step]], 1
            )
        return extra

    return Windows(unfold(h), unfold(s), torch.empty(0)), keep, ranges


class Inputs(NamedTuple):
    signals: Signals
    observed: Tensor
    predicted: Tensor

    def take(self, idx: Tensor | slice) -> Inputs:
        return Inputs(
            Signals(*(t[idx] for t in self.signals)), self.observed[idx], self.predicted[idx]
        )


@torch.no_grad()
def features(w: Windows, net: Dynamics) -> Inputs:
    x = encode(w, net)
    future = torch.cat([net.step(z, z.new_zeros(len(z), 25)) for z in x.latent.split(512)])
    v = x.now + net.velocity(future) - net.velocity(x.latent)
    return Inputs(x, torch.cat([x.now, x.latent], 1), torch.cat([v, future], 1))


def corrected(logits: Tensor, keys: Tensor, observed: Tensor) -> Tensor:
    """A single fixed-logit gradient matures exactly four ticks after issue."""
    b, n = logits.shape[:2]
    if logits.shape != (b, n, 7) or keys.shape != (b, n, 7, FEATURES) or observed.shape != (b, n):
        raise ValueError("Unaligned adaptation inputs")
    if n <= 4:
        return logits
    delta = F.one_hot(observed[:, 4:], 7) - logits[:, :-4].softmax(-1)
    updates = (keys[:, :-4] * delta.unsqueeze(-1)).sum(-2) * RATE
    # Limit the size of the geometric kernel even for very long recordings.
    carry = keys.new_zeros(b, 1, FEATURES)
    scores = [logits[:, :4]]
    for start in range(0, n - 4, 128):
        part = updates[:, start : start + 128]
        i = torch.arange(len(part[0]), device=keys.device)
        decay = DECAY ** (i[:, None] - i[None, :]).clamp_min(0).to(keys)
        weights = decay.tril() @ part + carry * (DECAY ** (i + 1).to(keys))[None, :, None]
        carry = weights[:, -1:]
        pos = slice(start + 4, start + 4 + part.size(1))
        scores.append(logits[:, pos] + (keys[:, pos] * weights.unsqueeze(2)).sum(-1).clamp(-2, 2))
    return torch.cat(scores, 1)


class Filter(Learner):
    def __init__(self, latent: bool):
        super().__init__()
        self.latent = latent
        self.cell = nn.GRU(67, 40, batch_first=True)
        self.read = nn.Sequential(nn.Linear(40, 64), nn.Tanh())

    def condition(
        self, x: Signals, error: Tensor, state: Tensor | None = None
    ) -> tuple[Signals, Tensor]:
        if not self.latent:
            error = F.pad(error[..., :3], (0, 64))
        trace, last = self.cell(error.asinh(), state)
        latent = x.latent + self.read(trace.flatten(0, 1))
        return x._replace(latent=latent), last

    def sequence(self, data: Inputs, width: int) -> tuple[Signals, Tensor]:
        obs = data.observed.view(-1, width, 67)
        pred = data.predicted.view_as(obs)
        error = F.pad(obs[:, 1:] - pred[:, :-1], (0, 0, 1, 0))
        x, _ = self.condition(data.signals, error)
        return x, directions(x.now).view(-1, width)


def replay(model: Filter, data: Inputs, ranges: list[tuple[int, int]]) -> tuple[Tensor, Tensor]:
    fixed = []
    online = []
    for a, b in ranges:
        x, now = model.sequence(data.take(slice(a, b)), b - a)
        p = model.model(x)
        keys = model.keys(x, p.logits)
        fixed.append(p.logits)
        online.append(corrected(p.logits[None, :, -1], keys[None], now)[0])
    return torch.cat(fixed), torch.cat(online)


class Source(NamedTuple):
    data: Inputs
    w: Windows
    starts: Tensor


def batch(groups: list[Source], rng: torch.Generator) -> tuple[Inputs, Tensor, Tensor]:
    indices = [
        g.starts[torch.randint(len(g.starts), (2,), generator=rng)].flatten() for g in groups
    ]
    parts = [g.data.take(i) for g, i in zip(groups, indices, strict=True)]
    signals = Signals(*(torch.cat(x) for x in zip(*(p.signals for p in parts), strict=True)))
    data = Inputs(
        signals, torch.cat([p.observed for p in parts]), torch.cat([p.predicted for p in parts])
    )
    v = torch.cat([g.w.series[i, 20::5, :3] for g, i in zip(groups, indices, strict=True)])
    motor = torch.cat([g.w.rpm[i] for g, i in zip(groups, indices, strict=True)])
    return data, v, motor


def fit(groups: list[Source], dev: Stream, net: Dynamics, arm: str) -> Filter:
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Filter(arm == "innovation")
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    w, anchors, ranges = dense(dev)
    valid = features(w, net)
    actual = directions(dev.data.series[:, -1, :3])
    current = directions(valid.signals.now[anchors])
    report(
        arm=arm,
        epoch=0,
        seed=SEED,
        train=sum(len(g.starts) for g in groups),
        validation=len(actual),
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for _ in range(STEPS):
            data, v, rpm = batch(groups, rng)
            x, now = model.sequence(data, WIDTH)
            p = model.model(x)
            keys = model.keys(x, p.logits).reshape(-1, WIDTH, 7, FEATURES)
            adaptive = corrected(p.logits[:, -1].reshape(-1, WIDTH, 7), keys, now)
            online = p._replace(logits=torch.cat([p.logits[:, :-1], adaptive.reshape(-1, 1, 7)], 1))
            cost = (loss(p, v, rpm, True) + loss(online, v, rpm, True)) / 2
            opt.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            _, scores = replay(model, valid, ranges)
            m = summary(actual, current, scores[anchors].argmax(1))
            report(
                arm=arm,
                epoch=epoch,
                epochs=EPOCHS,
                one_second=m["accuracy"],
                macro=m["macroRecall"],
            )
    return model


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    policy = digest(SPEC)
    net, _ = load_inputs(root)
    streams, audit = collect(root)
    groups = []
    for name in ("train", "extra"):
        g = streams[name]
        indices = training_rows(g.flights)
        # This only checks training clocks. Future velocities supply labels, never model input.
        left = indices[:, 0]
        if not torch.equal(g.data.series[left, 40, :3], g.data.series[left + 20, 20, :3]):
            raise ValueError("Training label delay changed")
        groups.append(Source(features(g.data, net), g.data, indices))
    save(out, "training", dict(sources=audit, clips=[len(g.starts) for g in groups]))
    models = {}
    for arm in ("control", "innovation"):
        model = fit(groups, streams["dev"], net, arm)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        models[arm] = dict(
            hash=fingerprint(model),
            sha=digest(path),
            parameters=sum(p.numel() for p in model.parameters()),
        )
    if fingerprint(net) != LATENT or digest(SPEC) != policy:
        raise ValueError("Changed encoder or training protocol")
    save(
        out,
        "checkpoints",
        dict(models=models, encoder=LATENT, training=digest(out / "training.json"), policy=policy),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.root, args.out)
