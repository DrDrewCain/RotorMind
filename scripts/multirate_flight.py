"""Route-free direction readout from motion JEPA and causal subsecond history.

Uses the verified TII, EuRoC and UZH-FPV files accepted by pilot_transfer.
The learned scoring function shares examples across signed directions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .diagnose_recorded import read, summary
from .flight_jepa import MotionJEPA, load_shadow, observation
from .forecast_transfer import read_flight
from .freestyle_replay import CHECKPOINT
from .pilot_transfer import relative, unseen
from .recorded_eval import EUROC, TEST, TRAIN, VALIDATION
from .recorded_words import digest
from .train_flight import directions


@dataclass
class Samples:
    features: Tensor
    actual: Tensor
    now: Tensor
    jepa: Tensor


@torch.no_grad()
def inputs(
    model: MotionJEPA, p: Tensor, v: Tensor, t: Tensor, hz: int
) -> tuple[Tensor, Tensor, Tensor]:
    """No forward differences, global trajectory scaling or inferred route."""
    if (
        hz not in (200, 500)
        or v.shape != p.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or t.ndim != 1
        or not len(t)
        or t.min() < hz
        or t.max() >= len(v)
    ):
        raise ValueError("Incomplete motion history")

    def state(idx: Tensor) -> Tensor:
        return torch.cat([p[idx], v[idx], v[(idx - 3 * hz // 20).clamp_min(0)]], 1)

    obs = observation(state(t - hz), state(t))
    output = model.forecast(obs)[2]
    scores = output[:, :7]
    current = directions(v[t])
    axis_features = [obs, output[:, None, 7:]]
    for parts in (1, 3, 6, 12, 20):
        lag = parts * hz // 20
        old = v[t - lag]
        delta = v[t] - old
        mean = (p[t] - p[t - lag]) * (hz / lag)
        # Constant-acceleration extrapolation at several trailing scales.
        axis_features.append(torch.stack([old, delta, mean, v[t] + delta * (hz / lag)], 1))
    series = torch.cat(axis_features, 1)
    signed = relative(series)
    extra = torch.stack([scores.log_softmax(-1), F.one_hot(current, 7).float()], 2)
    x = torch.cat([signed, extra], 2)
    if not x.isfinite().all():
        raise ValueError("Nonfinite observation")
    return x, current, scores.argmax(1)


def collect(
    model: MotionJEPA, p: Tensor, v: Tensor, stride: int, hz: int = 200, start: int = 0
) -> Samples:
    now = torch.arange(hz + start, len(v) - hz, stride)
    x, current, raw = inputs(model, p, v, now, hz)
    return Samples(x, directions(v[now + hz]), current, raw)


def zurich(root: Path, model: MotionJEPA, seen: set[str]) -> dict[str, Samples]:
    tracks, _ = unseen(root, seen)
    output = {}
    for name, _, seq in tracks:
        data = np.loadtxt(io.BytesIO((root / (name + ".txt")).read_bytes()), skiprows=1)
        xyz = data[:, [1, 3, 2]] * np.array([1.0, 1.0, -1.0])
        vel = np.zeros_like(xyz)
        vel[75:] = (xyz[75:] - xyz[:-75]) / (data[75:, 0] - data[:-75, 0])[:, None]
        s = collect(
            model,
            torch.tensor(xyz, dtype=torch.float32),
            torch.tensor(vel, dtype=torch.float32),
            500,
            500,
            150,
        )
        if not torch.equal(directions(seq[2:, 3:6]), s.actual) or not torch.equal(
            directions(seq[1:-1, 3:6]), s.now
        ):
            raise ValueError("Changed Zurich direction labels")
        output[name] = s
    return output


def training(root: Path, hashes: dict[str, str], model: MotionJEPA) -> Iterator[Samples]:
    paths = sorted(k for k in hashes if k.startswith(("piloted/", "autonomous/")))
    if len(paths) != 36 or sum(k.startswith("piloted/") for k in paths) != 18:
        raise ValueError("Expected 36 TII training flights")
    for name in paths:
        folder, file = name.split("/")
        path = root / folder / file
        if not file.endswith("_500hz_freq_sync.csv") or digest(path) != hashes[name]:
            raise ValueError("Unexpected training flight")
        v = read_flight(path)
        p = (v.double().cumsum(0) / 200).float()
        yield collect(model, p, v, 20)


def calibration(logits: Tensor, y: Tensor) -> Iterator[int]:
    """Feedback for time t+1 is available immediately before the next forecast."""
    if logits.shape != (len(y), 7) or not logits.isfinite().all():
        raise ValueError("Bad direction scores")
    bias = torch.zeros(7)
    for i, row in enumerate(logits):
        adjusted = row + bias
        yield int(adjusted.argmax())
        error = F.one_hot(y[i], 7) - adjusted.softmax(0)
        bias = (0.98 * bias + 0.15 * error).clamp(-1.0, 1.0)


def fit(
    train: list[Samples],
    dev: list[Samples],
    folder: Path,
    *,
    second_dev: list[Samples] | None = None,
) -> int:
    import xgboost as xgb

    x = torch.cat([d.features for d in train])
    y = torch.cat([d.actual for d in train])
    counts = torch.bincount(y, minlength=7).float()
    weights = (counts.max() / counts.clamp_min(1)).sqrt().clamp_max(4)
    data = xgb.DMatrix(
        x.flatten(0, 1).numpy(),
        label=F.one_hot(y, 7).flatten().numpy(),
        weight=weights[y].repeat_interleave(7).numpy(),
        nthread=1,
    )
    first = sum(len(b.actual) for b in dev)
    if second_dev:
        dev = dev + second_dev
    dev_x = torch.cat([d.features for d in dev]).flatten(0, 1).numpy()
    dev_y = torch.cat([d.actual for d in dev])
    dev_now = torch.cat([d.now for d in dev])
    params = dict(
        objective="binary:logistic",
        max_depth=5,
        eta=0.09,
        seed=719,
        nthread=1,
        tree_method="hist",
        max_bin=96,
    )
    net = xgb.Booster(params, cache=[data])
    print(
        json.dumps(dict(epoch=0, train=len(y), validation=len(dev_y), counts=counts.tolist())),
        flush=True,
    )
    best = -1.0
    selected = 0
    for i in range(96):
        net.update(data, i)
        if (i + 1) % 4:
            continue
        logits = torch.from_numpy(net.inplace_predict(dev_x, predict_type="margin")).view(-1, 7)
        ids = [slice(0, first), slice(first, None)] if second_dev else [slice(None)]
        reports = [summary(dev_y[j], dev_now[j], logits[j].argmax(1)) for j in ids]
        accuracy = sum(r["accuracy"] for r in reports) / len(reports)
        macro = sum(r["macroRecall"] for r in reports) / len(reports)
        val = accuracy + 0.25 * macro
        if val > best:
            best, selected = val, i + 1
            net.save_model(folder / "readout.ubj")
        print(
            json.dumps(
                dict(
                    epoch=i + 1,
                    epochs=96,
                    one_second=accuracy,
                    macro=macro,
                    climbs=[
                        sum(r["climbsCorrect"] for r in reports),
                        sum(r["climbs"] for r in reports),
                    ],
                )
            ),
            flush=True,
        )
    print(json.dumps(dict(selected=selected)), flush=True)
    return selected


def evaluate(path: Path, tracks: dict[str, Samples], expected: int) -> dict:
    import xgboost as xgb

    net = xgb.Booster(params={"nthread": 1})
    net.load_model(path.parent / "readout.ubj")
    events = []
    with path.open("x") as f:
        for key, d in tracks.items():
            rows = net.inplace_predict(d.features.flatten(0, 1).numpy(), predict_type="margin")
            logits = torch.from_numpy(rows).view(-1, 7)
            for i, pred in enumerate(calibration(logits, d.actual)):
                event = dict(
                    file=key,
                    t=i,
                    now=int(d.now[i]),
                    actual=int(d.actual[i]),
                    jepa=int(d.jepa[i]),
                    fixed=int(logits[i].argmax()),
                    adaptive=pred,
                )
                event.update(
                    probabilities=logits[i].softmax(0).tolist(),
                    prior=d.features[i, :, -2].exp().tolist(),
                )
                f.write(json.dumps(event) + "\n")
                events.append(event)
            f.flush()
    if len(events) != expected:
        raise ValueError("Changed test denominator")

    def col(k: str) -> Tensor:
        return torch.tensor([e[k] for e in events])

    return {
        key: summary(col("actual"), col("now"), col(key))
        for key in ("now", "jepa", "fixed", "adaptive")
    }


def run(root: Path, model: Path, out: Path, extra: bool) -> None:
    torch.set_num_threads(1)
    euroc = root / "euroc"
    if digest(model) != CHECKPOINT:
        raise ValueError("Unexpected JEPA checkpoint")
    net = load_shadow(model, euroc)
    hashes = torch.load(model, weights_only=True, map_location="cpu")["hashes"]
    bank = {}
    for name in EUROC:
        track = read((euroc / (name + ".csv")).read_bytes())
        if track.digest != hashes[name]:
            raise ValueError("Unexpected EuRoC data")
        bank[name] = collect(net, track.position, track.velocity, 10 if name in TRAIN else 200)
    train = [bank[k] for k in TRAIN]
    if extra:
        train.extend(training(root / "external", hashes, net))
    out.mkdir(exist_ok=False)
    selected = fit(train, [bank[k] for k in VALIDATION], out)
    held = zurich(root / "external/uzh-tracks", net, set(hashes.values()))
    result = dict(
        model=CHECKPOINT,
        selected=selected,
        training_flights=len(train),
        deployed=False,
        euroc=evaluate(out / "euroc.jsonl", {k: bank[k] for k in TEST}, 448),
        zurich=evaluate(out / "zurich.jsonl", held, 590),
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    run(args.root, args.model, args.out, args.extra)
