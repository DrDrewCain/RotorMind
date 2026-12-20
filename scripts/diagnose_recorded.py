"""Isolate recorded direction errors by holding target times and flight splits fixed.

The probes are discarded after scoring. Their training never consumes a validation
or test flight. All forecasts, including short horizons, use the same target times.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .recorded_eval import TRAIN, VALIDATION, TEST, trajectory, rotation_matrix, load_predictor
from .train_flight import ACTIONS, directions, evaluate

HZ = 200
SEEDS = (11, 37, 91)
CLIMB = ACTIONS.index("climb")


@dataclass
class Track:
    velocity: Tensor
    position: Tensor
    attitude: Tensor
    digest: str
    vertical_correlation: float
    sample_error_us: float


def read(raw: bytes) -> Track:
    _, _, _, labels = trajectory(raw)
    a = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)

    def transform(i: int) -> Tensor:
        return torch.tensor(a[:, [i, i + 2, i + 1]], dtype=torch.float32) * torch.tensor([1, 1, -1])

    pos, v = transform(1), transform(8)
    if not torch.equal(directions(v[2 * HZ :: HZ]), labels):
        raise ValueError("Direction labels disagree with the CSV")
    corr = float(np.corrcoef(np.gradient(a[:, 3], 1 / HZ), a[:, 10])[0, 1])
    rotation = rotation_matrix(torch.tensor(a[:, 4:8], dtype=torch.float32))
    return Track(
        v, pos, rotation, sha256(raw).hexdigest(), corr, float(np.max(abs(np.diff(a[:, 0]) - 5e6)) * 0.001)
    )


def observations(track: Track, lead: int = HZ, stride: int = HZ, rich: bool = False) -> tuple[Tensor, Tensor]:
    if not 0 < lead <= HZ or not 0 < stride <= HZ:
        raise ValueError("Invalid forecast sampling")
    v = track.velocity
    target = torch.arange(2 * HZ, len(v), stride)
    now = target - lead
    # All inputs end at issuance, even for a shorter lead. No route or position origin.
    blocks = [
        v[now],
        v[now] - v[now - HZ],
        track.position[now] - track.position[now - HZ] - v[now],
        v[now] - v[now - 30],
    ]
    if rich:
        for lag in (10, 80):
            blocks.append(v[now] - v[now - lag])
        for lag in (30, 90):
            rotation = track.attitude[now] @ track.attitude[now - lag].transpose(1, 2)
            blocks.append(rotation[:, :, 2] - torch.tensor([0.0, 0.0, 1.0]))
    return torch.cat(blocks, 1), directions(v[target])


def metrics(confusion: Tensor) -> dict:
    support = confusion.sum(1)
    tp = confusion.diag()
    pred = confusion.sum(0)
    return dict(
        n=int(support.sum()),
        correct=int(tp.sum()),
        accuracy=int(tp.sum()) / int(support.sum()),
        macroRecall=float((tp / support.clamp_min(1))[support > 0].mean()),
        climbs=int(support[CLIMB]),
        climbsCorrect=int(tp[CLIMB]),
        predictedClimbs=int(pred[CLIMB]),
        confusion=confusion.tolist(),
    )


def score(y: Tensor, pred: Tensor) -> dict:
    return metrics(torch.bincount(7 * y + pred, minlength=49).reshape(7, 7))


def summary(y: Tensor, current: Tensor, pred: Tensor) -> dict:
    result = score(y, pred)
    for key, mask in [("changed", current != y), ("steady", current == y)]:
        result[key] = dict(n=int(mask.sum()), correct=int((pred[mask] == y[mask]).sum()))
    return result


def fit(x: Tensor, y: Tensor, seed: int, architecture: str, weight: float) -> nn.Module:
    # Identical minibatch order and update budget at each seed. The linear and
    # nonlinear probes have the same inputs and the same class-weight schedule.
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[1]
    model: nn.Module = (
        nn.Linear(n, 7)
        if architecture == "linear"
        else nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 7))
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    weights = torch.bincount(y, minlength=7).float().clamp_min(1).pow(-weight)
    for _ in range(400):
        idx = torch.randint(len(y), (256,), generator=gen)
        loss = F.cross_entropy(model(x[idx]), y[idx], weight=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def trial(
    tracks: dict[str, Track],
    *,
    lead: int = HZ,
    rich: bool = False,
    stride: int = 10,
    weight: float = 0.0,
    architecture: str = "mlp",
    names: tuple[str, ...] = TRAIN,
) -> dict:
    def stack(group: tuple[str, ...], step: int) -> tuple[Tensor, Tensor]:
        streams = [observations(tracks[k], lead, step, rich) for k in group]
        return torch.cat([x for x, _ in streams]), torch.cat([y for _, y in streams])

    x, y = stack(names, stride)
    vx, vy = stack(VALIDATION, HZ)
    tx, ty = stack(TEST, HZ)
    current = directions(tx[:, :3])
    centre = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    train, dev, test = ((v - centre) / scale for v in (x, vx, tx))
    runs: list[dict] = []
    for seed in SEEDS:
        net = fit(train, y, seed, architecture, weight)
        with torch.no_grad():
            p = net(test).argmax(1)
            runs.append(
                dict(
                    seed=seed,
                    train=score(y, net(train).argmax(1)),
                    validation=score(vy, net(dev).argmax(1)),
                    test=summary(ty, current, p),
                )
            )
    return dict(
        leadMs=lead * 5,
        strideMs=stride * 5,
        architecture=architecture,
        rich=rich,
        weight=weight,
        trainingFlights=names,
        trainingRows=len(y),
        persistence=summary(ty, current, current),
        mean={
            split: {
                k: mean(r[split][k] for r in runs)
                for k in ("accuracy", "macroRecall", "climbsCorrect", "predictedClimbs")
            }
            for split in ("train", "validation", "test")
        },
        runs=runs,
    )


def check_log(path: Path, tracks: dict[str, Track]) -> dict:
    expected = [
        (name, i, int(label), int(directions(tracks[name].velocity[(i - 1) * HZ : i * HZ : HZ])[0]))
        for name in TEST
        for i, label in enumerate(observations(tracks[name])[1], 2)
    ]
    choices: list[int] = []
    with path.open() as log:
        for name, t, label, _ in expected:
            row = json.loads(next(log, "null"))
            if not row or (row["source"], row["t"], row["actual"]) != (name, t, ACTIONS[label]):
                raise ValueError("Live log does not match recorded targets")
            choices.append(ACTIONS.index(row["predicted"]))
    y = torch.tensor([item[2] for item in expected])
    now = torch.tensor([item[3] for item in expected])
    pred = torch.tensor(choices)
    return dict(
        **summary(y, now, pred),
        climbFromOther=int(((y == CLIMB) & (now != y)).sum()),
        climbCases=[
            dict(flight=name, t=t, issuedDuring=ACTIONS[current], predicted=ACTIONS[int(pred[i])])
            for i, (name, t, label, current) in enumerate(expected)
            if label == CLIMB
        ],
    )


def run(folder: Path, log: Path, output: Path, models: list[Path]) -> None:
    torch.set_num_threads(1)
    raw = {k: (folder / (k + ".csv")).read_bytes() for k in TRAIN + VALIDATION + TEST}
    tracks = {k: read(r) for k, r in raw.items()}
    if len({v.digest for v in tracks.values()}) != len(tracks):
        raise ValueError("Repeated recording")
    counts = {}
    for name, group in (("train", TRAIN), ("validation", VALIDATION), ("test", TEST)):
        y = torch.cat([observations(tracks[k])[1] for k in group])
        counts[name] = torch.bincount(y, minlength=7).tolist()
    live = check_log(log, tracks)
    existing = {}
    for path in models:
        nets, meta = load_predictor(path)
        if meta["frame"] not in ("motion-only-v1", "inertial-v1"):
            raise ValueError("Expected route-free checkpoint")
        known = {**meta["train"], **meta["validation"]}
        if any(k in known or tracks[k].digest in known.values() for k in TEST):
            raise ValueError("Test overlap")
        parts = [trajectory(raw[k], inertial=meta["frame"] == "inertial-v1") for k in TEST]
        report = evaluate(nets, tuple(torch.cat(z) for z in zip(*parts, strict=True)))
        # All 20 start phases at 50 ms intervals. Overlapping rows are a
        # sensitivity test and must never inflate the independent sample count.
        dense = [trajectory(raw[k], stride=10, inertial=meta["frame"] == "inertial-v1") for k in TEST]
        combined = evaluate(nets, tuple(torch.cat(z) for z in zip(*dense, strict=True)))
        existing[path.name] = dict(
            shiftedGrid=metrics(torch.tensor(combined["confusion"])),
            **metrics(torch.tensor(report["confusion"])),
            hash=meta["sha256"],
            frame=meta["frame"],
        )
    cases: dict[str, dict] = {
        "motion": {},
        "linear": dict(architecture="linear"),
        "sparse": dict(stride=HZ),
        "weighted": dict(weight=0.5),
        "fullBalance": dict(weight=1.0),
        "attitude": dict(rich=True),
        "halfSecond": dict(lead=100),
        "quarterSecond": dict(lead=50),
        "tenthSecond": dict(lead=20),
    }
    # Average all pairs so an unusually easy or difficult pair cannot drive the data comparison.
    for i, pair in enumerate(combinations(TRAIN, 2)):
        cases[f"pair{i}"] = dict(names=pair)
    experiments = {}
    print(json.dumps(dict(epoch=0, train=sum(counts["train"]), validation=sum(counts["test"]))), flush=True)
    for i, (name, config) in enumerate(cases.items(), 1):
        r = trial(tracks, **config)
        experiments[name] = r
        print(
            json.dumps(
                dict(
                    epoch=i,
                    epochs=len(cases),
                    case=name,
                    accuracy=r["mean"]["test"]["accuracy"],
                    persistence=r["persistence"]["accuracy"],
                )
            ),
            flush=True,
        )
    pair_scores = [r["mean"]["test"]["accuracy"] for k, r in experiments.items() if k.startswith("pair")]
    audit = dict(
        twoFlightMean=mean(pair_scores),
        twoFlightRange=[min(pair_scores), max(pair_scores)],
        classes=ACTIONS,
        alignedCounts=counts,
        live=live,
        checkpoints=existing,
        flights={
            k: dict(hash=t.digest, verticalCorrelation=t.vertical_correlation, maxPeriodErrorUs=t.sample_error_us)
            for k, t in tracks.items()
        },
        experiments=experiments,
    )
    with output.open("x") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "log", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("models", type=Path, nargs="*")
    args = parser.parse_args()
    run(args.folder, args.log, args.output, args.models)
