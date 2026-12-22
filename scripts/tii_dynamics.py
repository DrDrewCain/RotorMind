"""TII Racing recorded autonomous and piloted flight. No geometry or route features."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from .dynamics_trial import (
    Bank,
    POLICY,
    score_paths,
    rotate_actions,
    horizons,
    start,
    state_probes,
    resample,
)
from .flight_dynamics import Dynamics, probe
from .freestyle_replay import CHECKPOINT
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

TRANSFER = POLICY.with_name("dynamics-transfer.json")
FORCE = POLICY.with_name("force-policy.json")
COURSES = ("ellipse", "lemniscate", "trackRATM")


def read(path: Path, stride: int) -> Tensor:
    fields = [
        "elapsed_time",
        *[f"drone_velocity_linear_{k}" for k in "xyz"],
        *[f"drone_rot[{k}]" for k in (6, 7, 8)],
        *[f"channels_{k}" for k in ("roll", "pitch", "thrust", "yaw")],
        "vbat",
        *[f"thrust[{k}]" for k in range(4)],
    ]
    with path.open() as stream:
        header = stream.readline().strip().split(",")
        if any(header.count(k) != 1 for k in fields):
            raise ValueError("Unknown TII schema")
        data = np.loadtxt(stream, delimiter=",", usecols=[header.index(k) for k in fields], ndmin=2)
    if (
        len(data) < 1001
        or not np.isfinite(data).all()
        or not np.allclose(np.diff(data[:, 0]), 0.002, atol=1e-6)
    ):
        raise ValueError(f"Invalid recording {path.name}")
    a = torch.tensor(data[::25], dtype=torch.float32)
    # TII's flattened rotation stores body up in indices 6:9.
    v = a[:, [1, 3, 2]] * a.new_tensor([1, 1, -1])
    n = a[:, [4, 6, 5]] * a.new_tensor([1, 1, -1])
    u = (a[:, 7:11] - 1500) / 500
    effort = a[:, 12:16].mean(1) * a[:, 11]
    s = torch.cat([v, n, u, effort[:, None]], 1)
    return s[torch.arange(0, len(s) - 40, stride)[:, None] + torch.arange(41)]


def collect(root: Path, known: dict[str, str], group: str) -> tuple[Bank, Tensor, Bank, Tensor]:
    train: list[tuple[str, Tensor]] = []
    test: list[tuple[str, Tensor]] = []
    for i in range(1, 19):
        course = COURSES[(i - 1) // 6]
        name = f"flight-{i:02}{group[0]}-{course}"
        key = group + "/" + name + "_500hz_freq_sync.csv"
        path = root / "external" / key
        if digest(path) != known[key]:
            raise ValueError("TII file mismatch")
        held = (i - 1) % 6 >= 4
        (test if held else train).append((name, read(path, 20 if held else 1)))

    def join(records: list[tuple[str, Tensor]]) -> tuple[Bank, Tensor]:
        a = torch.cat([s for _, s in records])
        bank = Bank(a[:, :, :6], torch.zeros(len(a), 4, 25), [k for k, s in records for _ in s])
        return bank, a

    train_bank, train_series = join(train)
    test_bank, test_series = join(test)
    return train_bank, train_series, test_bank, test_series


def force_features(a: Tensor, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    v, n, f = a[:, 20, :3], a[:, 20, 3:6], a[:, 20, 10:11]
    act = torch.cat([n, n * f, n * f.square()], 1)
    speed = torch.cat([act, v, v * v.norm(dim=1, keepdim=True)], 1)
    return act, speed, torch.cat([speed, z], 1)


def acceleration(t: Tensor, b: Tensor, x: Tensor, q: Tensor, flights: list[str]) -> dict:
    y = (t[:, 22, :3] - t[:, 20, :3]) * 10
    target = (b[:, 22, :3] - b[:, 20, :3]) * 10
    preds = [
        probe(a, y, s) for a, s in zip(force_features(t, x), force_features(b, q), strict=True)
    ]
    fast = b[:, 20, :3].norm(dim=1) >= 5
    results = {}
    for name, mask in [("all", torch.ones_like(fast)), ("under_5", ~fast), ("at_least_5", fast)]:
        if not mask.any():
            continue
        errors = [float((v[mask] - target[mask]).square().sum(1).mean().sqrt()) for v in preds]
        files = [k for k, take in zip(flights, mask, strict=True) if take]
        results[name] = dict(
            n=len(files),
            orientation_effort=errors[0],
            with_speed=errors[1],
            with_state=errors[2],
            speed_interval=resample(files, target[mask], preds[0][mask], preds[1][mask]),
            latent_interval=resample(files, target[mask], preds[1][mask], preds[2][mask]),
        )
    return results


def compare(train: Bank, t: Tensor, test: Bank, b: Tensor, net: Dynamics) -> dict:
    x, q = start(net, train), start(net, test)
    shuffled = rotate_actions(b[:, :, 6:10], test.flights)
    predictions: dict[str, list[Tensor]] = {}
    for i in range(25, 41, 5):
        y = t[:, i, :3] - t[:, 20, :3]
        for method, slice_, controls in [
            ("state", slice(0, 0), b[:, :, 6:10]),
            ("past", slice(0, 21), b[:, :, 6:10]),
            ("offline_control", slice(21, i + 1), b[:, :, 6:10]),
            ("offline_shifted", slice(21, i + 1), shuffled),
        ]:
            u = torch.cat([x, t[:, slice_, 6:10].flatten(1)], 1)
            v = torch.cat([q, controls[:, slice_].flatten(1)], 1)
            predictions.setdefault(method, []).append(b[:, 20, :3] + probe(u, y, v))
    scores = {k: horizons(test, torch.stack(vals, 1)) for k, vals in predictions.items()}
    return dict(
        probes=state_probes(x, q, train, test),
        commands=scores,
        acceleration=acceleration(t, b, x, q, test.flights),
    )


@torch.no_grad()
def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    previous = root / "centered-run-183/motion.pt"
    if digest(previous) != CHECKPOINT:
        raise ValueError("Wrong log manifest")
    known = torch.load(previous, weights_only=True, map_location="cpu")["hashes"]
    prior = root / "dynamics-01"
    m = json.loads((prior / "selection.json").read_bytes())
    path = prior / "dynamics.pt"
    if m["policy"] != digest(POLICY) or m["sha"] != digest(path):
        raise ValueError("Wrong dynamics checkpoint")
    net = Dynamics().eval().requires_grad_(False)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    results = {}
    for group in ("autonomous", "piloted"):
        train, t, b, a = collect(root, known, group)
        scores, meta = score_paths(out, group, b, net)
        arms = compare(train, t, b, a, net)
        per_course = {}
        for course in COURSES:
            idx = [i for i, k in enumerate(b.flights) if k.endswith(course)]
            one = Bank(b.series[idx], b.command[idx], [b.flights[i] for i in idx])
            per_course[course] = horizons(one, net(one.series[:, :21]))
        results[group] = dict(
            scores=scores,
            by_course=per_course,
            **meta,
            **arms,
            training_rows=len(t),
            probe_training=sorted(set(train.flights)),
            evaluation=sorted(set(b.flights)),
        )
    if fingerprint(net) != m["hash"]:
        raise ValueError("Checkpoint changed")
    save(
        out,
        "results",
        dict(
            policy=digest(TRANSFER),
            force=digest(FORCE),
            checkpoint=m["hash"],
            manifest=CHECKPOINT,
            groups=results,
            confirmatory=False,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
