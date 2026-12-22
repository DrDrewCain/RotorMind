"""Learn one-second direction corrections from the last six telemetry samples.

The base experts retain displacement prediction. A small temporal head shares
the same local axes and class ordering. Its inputs never include orders, route
geometry, identifiers, the observation clock or future readings.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .recorded_eval import TRAIN, VALIDATION, TEST, load_predictor, trajectory
from .train_flight import directions, local_actions, local_frame, examples

HISTORY = 6
WIDTH = HISTORY * 16 + 7 + 19
FORMAT = "temporal-direction-v3"


def head() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(WIDTH, 128), nn.SiLU(), nn.Dropout(0.24), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 7)
    )


def windows(values: Tensor) -> Tensor:
    """At t, construct [t-5,...,t]. Replicate the first reading for short tracks."""
    t = torch.arange(len(values))[:, None]
    return values[(t + torch.arange(1 - HISTORY, 1)).clamp_min(0)]


def features(history: Tensor, axes: Tensor, signs: Tensor, prior: Tensor) -> Tensor:
    n = len(history)

    def local(v: Tensor) -> Tensor:
        return v.gather(2, axes[:, None, :].expand(-1, HISTORY, -1)) * signs[:, None, :]

    pos = history[:, :, :3]
    v = local(history[:, :, 3:6])
    acc = local(history[:, :, 3:6] - history[:, :, 6:9]) / 0.15
    delta = local(pos - pos[:, -1:, :])
    # Duration of a pause and the altitude profile distinguish landing from cruise.
    peak = v.abs().amax(2, keepdim=True)
    fields = torch.cat(
        [
            v.asinh(),
            acc.asinh(),
            delta.asinh(),
            v.abs().asinh(),
            (peak < 0.25).float(),
            (peak < 0.001).float(),
            peak.asinh(),
            pos[:, :, 1:2].asinh(),
        ],
        2,
    )
    # Acceleration relative to the direction of travel and the observed
    # braking distance carry more information than the speed alone.
    speed = v.norm(dim=2)
    moving = speed[:, -1:] > 0.01
    current = v[:, -1]
    a = acc[:, -1]
    braking = -(current * a).sum(1, keepdim=True) / speed[:, -1:].clamp_min(0.01)
    dt = (speed[:, -1:] / braking.clamp_min(0.1)).clamp_max(3.0)
    travel = -delta[:, -2]
    prior_speed = v[:, -2]
    derived = torch.cat(
        [
            current.abs().sub(0.25).mul(10).tanh(),
            a.abs().asinh(),
            (current + a).asinh(),
            (travel - current).asinh(),
            (travel - (current + prior_speed) * 0.5).asinh(),
            braking.asinh(),
            dt,
            moving.float(),
            (speed < 0.01).float().flip(1).cumprod(1).sum(1, keepdim=True) / HISTORY,
        ],
        1,
    )
    return torch.cat([fields.reshape(n, -1), prior.detach().clamp(-12, 12) / 5, derived], 1)


def recorded(folder: Path, names: tuple[str, ...], stride: int) -> Iterator[Tensor]:
    for name in names:
        path = folder / (name + ".csv")
        trajectory(path.read_bytes())  # verify the EuRoC schema, sample rate and finite values
        with path.open() as stream:
            rows = csv.reader(stream)
            next(rows)
            raw = torch.tensor(
                [[float(r[1]), float(r[3]), -float(r[2]), float(r[8]), float(r[10]), -float(r[9])] for r in rows]
            )
        for offset in range(0, 200, stride):
            t = torch.arange(offset, len(raw), 200)
            seq = torch.cat([raw[t], raw[(t - 30).clamp_min(0), 3:]], 1)
            yield seq


def episodes(path: Path, seen: set[str]) -> Iterator[tuple[str, Tensor]]:
    prev = ""
    track: list[list[float]] = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row.get("source"), str) or not row["source"]:
                raise ValueError("Missing simulation identity")
            if row["source"] != prev:
                if track:
                    yield prev, torch.tensor(track, dtype=torch.float32)
                prev = row["source"]
                if not prev or prev in seen:
                    raise ValueError("Repeated simulation")
                seen.add(prev)
                track = []
            if (
                type(row["t"]) is not int
                or row["t"] != len(track)
                or len(row["values"]) != 9
                or not all(type(v) in (int, float) and -1e6 <= v <= 1e6 for v in row["values"])
            ):
                raise ValueError("Discontinuous telemetry")
            track.append(row["values"])
    if track:
        yield prev, torch.tensor(track, dtype=torch.float32)


def simulated(path: Path, seen: set[str]) -> Iterator[Tensor]:
    for _, seq in episodes(path, seen):
        yield seq


@torch.no_grad()
def batch(
    sequences: Iterator[Tensor], nets: nn.ModuleList, augment: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    rows = []
    for values in sequences:
        if len(values) < 3 or not values.isfinite().all():
            raise ValueError("Invalid motion samples")
        for yaw in [0, 0.39, 0.78, 1.17] if augment else [0]:
            p = values.clone()
            p[:, :3] -= values[0, :3]
            if yaw:
                c, s = torch.tensor(yaw).cos(), torch.tensor(yaw).sin()
                p = (p.reshape(-1, 3) @ torch.tensor([[c, 0, -s], [0, 1, 0], [s, 0, c]])).reshape(-1, 9)
            track = torch.zeros(len(p), 13)
            track[:, 0] = torch.arange(len(p))
            track[:, 1:4], track[:, 5:8] = p[:, :3], p[:, 3:6]
            sensors = torch.zeros(len(p), 33)
            sensors[:, :3] = p[:, 6:]
            x, v, dx, y = examples(track, 1.0, sensors, motion_only=True)
            rows.append((windows(p)[1:-1], x, v, dx, y))
    if not rows:
        raise ValueError("No windows")
    w, x, v, dx, y = [torch.cat(col) for col in zip(*rows, strict=True)]
    local_x, axes, signs = local_frame(x, v)
    labels = (local_actions(axes, signs) == y[:, None]).long().argmax(1)
    moving = directions(v) != 0
    z = torch.where(moving[:, None], nets[1](local_x), nets[0](local_x))
    error = (dx - v.scatter_add(1, axes, z[:, 7:] * signs)).norm(dim=1)
    return features(w, axes, signs, z[:, :7]), z[:, :7], labels, error


def assess(scores: Tensor, y: Tensor) -> dict:
    correct = scores.argmax(1) == y
    vertical = (y == 3) | (y == 4)
    return dict(
        count=len(y),
        correct=int(correct.sum()),
        accuracy=float(correct.float().mean()),
        vertical=int(vertical.sum()),
        verticalCorrect=int((correct & vertical).sum()),
    )


@dataclass(frozen=True)
class Temporal:
    model: nn.Sequential
    gains: dict[str, float]
    vertical: dict[str, float]
    sources: frozenset[str]
    recordings: frozenset[str]


def load(path: Path, meta: dict) -> Temporal:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT or data["base"] != meta["sha256"]:
        raise ValueError("Different temporal model or base")
    model = head()
    model.load_state_dict(data["model"])
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("Invalid temporal weights")
    gains = {name: float(data["metrics"][name]["gain"]) for name in ("recorded", "simulated")}
    if not all(0 <= v <= 1 for v in gains.values()):
        raise ValueError("Invalid temporal gain")
    bias = {name: float(data["metrics"][name]["bias"]) for name in gains}
    if not all(0 <= v <= 0.8 for v in bias.values()):
        raise ValueError("Invalid vertical calibration")
    if set(data["training"]) & set(data["validation"]):
        raise ValueError("Overlapping training and validation flights")
    return Temporal(
        model.eval().requires_grad_(False),
        gains,
        bias,
        frozenset(data["training"] + data["validation"]),
        frozenset(data["recordings"]),
    )


def quality(result: dict) -> float:
    vertical = result["verticalCorrect"] / max(1, result["vertical"])
    return float(result["accuracy"] + 0.025 * vertical - 0.01 * result["loss"])


def train(base: Path, flights: Path, folder: Path, out: Path, epochs: int) -> None:
    if epochs < 1:
        raise ValueError("Expected positive epochs")
    torch.set_num_threads(2)
    torch.manual_seed(191)
    nets, meta = load_predictor(base)
    keys = [sha256((flights / (n + ".csv")).read_bytes()).hexdigest() for n in TRAIN + VALIDATION + TEST]
    if len(keys) != len(set(keys)) or meta["frame"] != "motion-only-v1":
        raise ValueError("Repeated recording or incompatible expert")
    if set(keys[-len(TEST) :]) & set([*meta["train"].values(), *meta["validation"].values()]):
        raise ValueError("Base saw test data")
    out.mkdir(exist_ok=False)
    seen: set[str] = set()
    sim = batch(simulated(folder / "train.jsonl", seen), nets)
    train_sources = sorted(seen)
    dev_sim = batch(simulated(folder / "dev.jsonl", seen), nets)
    real = batch(recorded(flights, TRAIN, 10), nets, True)
    dev_real = batch(recorded(flights, VALIDATION, 200), nets)
    x, prior, y, _ = [torch.cat([a, b]) for a, b in zip(real, sim, strict=True)]
    print(json.dumps(dict(epoch=0, train=len(x), validation=len(dev_sim[0]) + len(dev_real[0]))), flush=True)
    model = head()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = -1.0
    gains = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(384):
            target = y[ids]
            change = model(x[ids])
            scores = prior[ids] + change
            w = 1 + 0.18 * ((target == 3) | (target == 4)).float()
            loss = (w * F.cross_entropy(scores, target, reduction="none")).mean() + 0.005 * change.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        with torch.no_grad():
            model.eval()
            stats = {}
            for name, (vx, p, t, err) in [("recorded", dev_real), ("simulated", dev_sim)]:
                change = model(vx)
                control = assess(p, t)

                def candidate(gain: float, bias: float) -> dict:
                    z = p + gain * change
                    z[:, 3:5] += bias
                    return dict(
                        **assess(z, t), control=control, loss=F.cross_entropy(z, t).item(), gain=gain, bias=bias
                    )

                options = [candidate(g, b) for g in gains for b in (0.0, 0.2, 0.4, 0.6, 0.8)]
                eligible = [
                    o
                    for o in options
                    if o["correct"] >= control["correct"] and o["verticalCorrect"] >= control["verticalCorrect"]
                ]
                stats[name] = max(eligible, key=quality)
            score = sum(quality(r) for r in stats.values())
            print(
                json.dumps(
                    dict(
                        epoch=epoch,
                        epochs=epochs,
                        recorded=stats["recorded"]["accuracy"],
                        simulated=stats["simulated"]["accuracy"],
                        metrics=stats,
                    )
                ),
                flush=True,
            )
            if score > best:
                torch.save(
                    dict(
                        format=FORMAT,
                        model=model.state_dict(),
                        base=meta["sha256"],
                        epoch=epoch,
                        metrics=stats,
                        training=train_sources,
                        validation=sorted(seen - set(train_sources)),
                        recordings=keys[: -len(TEST)],
                    ),
                    out / "history.pt",
                )
                best = score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "flights", "folder", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=36)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected positive epochs")
    train(args.base, args.flights, args.folder, args.output, args.epochs)
