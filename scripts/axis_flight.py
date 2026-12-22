"""Compare single-step and intermediate-target JEPA learning on recorded motion."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.world.jepa import Encoder, Predictor, frozen_copy, ema_update
from .climb_transfer import assess
from .diagnose_recorded import summary
from .flight_jepa import alignment
from .flight_recall import HZ, report
from .freestyle_replay import CHECKPOINT
from .marker_flight import confidence
from .pelican_flight import load_sets
from .recorded_words import digest
from .temporal_flight import decisions
from .train_flight import directions, routes
from .world_adapter import fingerprint

EPOCHS = 32
SEED = 7607
WIDTH = 32
OFFSETS = [-20, -16, -12, -9, -6, -4, -2, -1, 0]


def windows(track: Tensor, stride: int, delay: int) -> Tensor:
    """Return measured histories. Only index zero may enter an inference call."""
    if (
        stride not in (1, HZ)
        or delay not in (0, 1)
        or track.ndim != 2
        or track.shape[1] != 6
        or len(track) <= 2 * HZ + delay
        or not track.isfinite().all()
    ):
        raise ValueError("Invalid track or cadence")
    origin = torch.arange(HZ, len(track) - HZ - delay, stride)
    steps = torch.tensor([0, 5 + delay, 10 + delay, 15 + delay, HZ + delay])
    ids = origin[:, None, None] + steps[:, None] + torch.tensor(OFFSETS)
    return track[ids, 3:]


def views(velocity: Tensor) -> Tensor:
    """Seven scores share one representation, independent of horizontal axis naming."""
    if velocity.ndim != 3 or velocity.shape[1:] != (9, 3) or not velocity.isfinite().all():
        raise ValueError("Expected finite velocity histories")
    x, y, z = velocity.unbind(2)
    zero = torch.zeros_like(x)
    signed = torch.stack((zero, x, -x, y, -y, z, -z), 1)
    speed = velocity.norm(dim=2).unsqueeze(1)
    peak = velocity.abs().amax(2).unsqueeze(1)
    delta = (velocity - velocity[:, -1:]).norm(dim=2).unsqueeze(1)
    margin = signed - peak
    margin[:, 0] = 0.25 - peak[:, 0]
    kind = velocity.new_tensor([[1, 0], [0, 0], [0, 0], [0, 1], [0, -1], [0, 0], [0, 0]])
    shared = torch.cat([speed, delta, y[:, None]], 2).expand(-1, 7, -1)
    return torch.cat(
        [signed.asinh(), (signed * 4).tanh(), margin.asinh(), shared.asinh(),
         kind.expand(len(velocity), -1, -1)],
        dim=2,
    )


class AxisForecast(nn.Module):
    """Shared encoder with one active readout chosen from the last measured velocity."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder(56, WIDTH, 64)
        self.predictor = Predictor(WIDTH, WIDTH, 64)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1)) for _ in range(2)]
        )

    def forecast(self, history: Tensor, steps: int) -> tuple[Tensor, Tensor, Tensor]:
        if steps not in (1, 4):
            raise ValueError("Expected a direct or four-stage prediction")
        start = self.encoder(views(history))
        z = start
        future = []
        for _ in range(steps):
            pooled = z.amax(1, keepdim=True).expand_as(z)
            z = self.predictor(z, pooled)
            future.append(z)
        path = torch.stack(future, 1)
        scores = z.new_empty(len(history), steps, 7)
        for expert, ids in zip(self.experts, routes(history[:, -1]), strict=True):
            if len(ids):
                scores[ids] = expert(path[ids]).squeeze(-1)
        return start, path, scores

    def forward(self, history: Tensor, steps: int) -> Tensor:
        return self.forecast(history, steps)[2]


def loss(model: AxisForecast, teacher: nn.Module, data: Tensor, steps: int) -> Tensor:
    start, pred, logits = model.forecast(data[:, 0], steps)
    future = data[:, -steps:].flatten(0, 1)
    with torch.no_grad():
        target = teacher(views(future))
    ce = F.cross_entropy(
        logits.flatten(0, 1), directions(future[:, -1]),
        weight=data.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1]),
    )
    # Center separately for every axis so that a static class code cannot satisfy alignment.
    a = pred.flatten(0, 1)
    je = alignment((a - a.mean(0)).flatten(0, 1), (target - target.mean(0)).flatten(0, 1), False)
    return ce + 0.2 * je + 0.1 * F.relu(0.5 - start.std(0, correction=0)).mean()


def transitions(group: Tensor) -> Tensor:
    """Only call on training windows. Never use an outcome to route inference."""
    ids = torch.where(directions(group[:, 0, -1]) != directions(group[:, -1, -1]))[0]
    if not len(ids):
        raise ValueError("No changes in training source")
    return ids


def draw(group: Tensor, rng: torch.Generator, changes: Tensor | None) -> Tensor:
    ids = torch.randint(len(group), (32 if changes is None else 16,), generator=rng)
    if changes is not None:
        ids = torch.cat([ids, changes[torch.randint(len(changes), (16,), generator=rng)]])
    return group[ids]


def fit(
    groups: list[Tensor], dev: Tensor, steps: int, *, epochs: int = EPOCHS, batches: int = 40,
    additional: Tensor | None = None, emphasize: bool = False,
) -> tuple[AxisForecast, int]:
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    student = AxisForecast()
    teacher = frozen_copy(student.encoder).eval()
    opt = torch.optim.AdamW(student.parameters(), lr=0.002, weight_decay=0.01)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * batches)
    best = -1.0
    selected = 0
    change_ids = [transitions(g) if emphasize else None for g in groups]
    valid = [dev] if additional is None else [dev, additional]
    arm = "changes" if emphasize else "natural"
    report(epoch=0, arm=arm, seed=SEED, extra=steps == 4,
           train=sum(map(len, groups)), validation=sum(map(len, valid)))
    for epoch in range(1, epochs + 1):
        student.train()
        for _ in range(batches):
            data = torch.cat([draw(g, rng, ids) for g, ids in zip(groups, change_ids, strict=True)])
            opt.zero_grad(set_to_none=True)
            error = loss(student, teacher, data, steps)
            error.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            ema_update(teacher, student.encoder, 0.99)
        student.eval()
        with torch.no_grad():
            metrics = [
                summary(directions(v[:, -1, -1]), directions(v[:, 0, -1]),
                        student(v[:, 0], steps)[:, -1].argmax(1))
                for v in valid
            ]
        changed = sum(m["changed"]["correct"] / max(1, m["changed"]["n"]) for m in metrics) / len(metrics)
        accuracy = sum(m["accuracy"] for m in metrics) / len(metrics)
        macro = sum(m["macroRecall"] for m in metrics) / len(metrics)
        score = accuracy + 0.25 * (macro + changed)
        report(
            arm=arm, extra=steps == 4, epoch=epoch, epochs=epochs, one_second=accuracy,
            changes=changed, macro=macro, by_source=[m["accuracy"] for m in metrics],
            climb=[sum(m[k] for m in metrics) for k in ("climbsCorrect", "climbs")],
        )
        if score > best:
            selected, best = epoch, score
            state = deepcopy(student.state_dict())
    if not selected:
        raise ValueError("No finite development scores")
    student.load_state_dict(state)
    report(selected=selected, arm=arm, extra=steps == 4)
    return student.eval().requires_grad_(False), selected


@torch.no_grad()
def replay(
    key: str, track: Tensor, delay: int, nets: list[AxisForecast], reference: list[dict]
) -> list[dict]:
    b = windows(track, HZ, delay)
    x = b[:, 0]
    now, actual = directions(x[:, -1]), directions(b[:, -1, -1])
    if any(
        (r["file"], r["t"], r["now"], r["actual"]) != (key, i, n, a)
        for i, (r, n, a) in enumerate(zip(reference, now.tolist(), actual.tolist(), strict=True))
    ):
        raise ValueError("Target or forecast clock changed")
    logits = [
        torch.cat([m(chunk, steps)[:, -1] for chunk in x.split(128)])
        for m, steps in zip(nets, (1, 4), strict=True)
    ]
    jepa = torch.tensor([r["jepa"] for r in reference])
    return decisions(key, logits, (x, x, now, actual, jepa), lag=1 + delay)


def run(root: Path, out: Path) -> None:
    from collections import defaultdict

    torch.set_num_threads(2)
    parent = root / "centered-run-183/motion.pt"
    if digest(parent) != CHECKPOINT:
        raise ValueError("Unrecognized reference recordings")
    known = torch.load(parent, weights_only=True, map_location="cpu")["hashes"]
    banks, dev, tests, sources = load_sets(root, known)
    prior = root / "pelican-01"
    if json.loads(json.dumps(sources)) != json.loads((prior / "sources.json").read_bytes()):
        raise ValueError("Flight membership changed")
    if [len(b) for b in banks[:3]] != [5, 18, 30] or len(banks[-1]) != 36:
        raise ValueError("Training group mismatch")
    out.mkdir(exist_ok=False)
    groups = [torch.cat([windows(b, 1, int(i == 4)) for b in g]) for i, g in enumerate(banks)]
    valid = torch.cat([windows(b, HZ, 0) for b in dev])
    selected = []
    nets: list[AxisForecast] = []
    for steps in (1, 4):
        net, selection = fit(groups, valid, steps)
        path = out / f"axis-{steps}.pt"
        torch.save(net.state_dict(), path)
        restored = AxisForecast()
        restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if fingerprint(net) != fingerprint(restored):
            raise ValueError("Reloaded weights differ")
        nets.append(restored.eval().requires_grad_(False))
        selected.append(selection)
    hashes = [fingerprint(m) for m in nets]
    scores = {}
    for label, tracks in tests.items():
        reference: dict[str, list[dict]] = defaultdict(list)
        for line in (prior / (label + ".jsonl")).read_bytes().splitlines():
            row = json.loads(line)
            reference[row["file"]].append(row)
        if set(tracks) != set(reference):
            raise ValueError("Track membership changed")
        events = []
        for key, track in tracks.items():
            lag = int(label == "pelican")
            rows = replay(key, track, lag, nets, reference[key])
            if rows != replay(key, track, lag, nets, reference[key]):
                raise ValueError("Repeated predictions differ")
            events.extend(rows)
        (out / (label + ".jsonl")).write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in events))
        scores[label] = dict(**assess(events), interval=confidence(events))
        s = scores[label]["adaptive"]
        report(dataset=label, n=s["n"], accuracy=s["accuracy"], changed=s["changed"],
               climb=[s["climbsCorrect"], s["climbs"]])
    if hashes != [fingerprint(m) for m in nets] or scores["euroc"]["adaptive"]["n"] != 448:
        raise ValueError("Benchmark or checkpoint changed")
    result = dict(
        sources=digest(prior / "sources.json"), hashes=hashes, selected=selected,
        samples=list(map(len, groups)), parameters=sum(p.numel() for p in nets[1].parameters()),
        scores=scores, replay_identical=True, independent=False, deployed=False,
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
