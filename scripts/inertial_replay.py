"""Causal EuRoC IMU ablation for the route-free motion JEPA shadow.

Source: ETH Zurich Autonomous Systems Lab, doi:10.3929/ethz-b-000690084.
These are reference-state forecasts with measured sensor inputs. The benchmark
does not include online estimation of position, attitude or velocity.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diagnose_recorded import Track, read, summary
from .flight_jepa import MotionJEPA, load_shadow
from .recorded_eval import EUROC, TRAIN, VALIDATION, TEST
from .train_flight import directions

HZ = 200
# Hash the sequence name and both complete CSV contents for all eleven paired flights.
BANK = "10d02419904885f19f7cada8b4e4ac967e446d644cc5610cc702e56b4884cc30"
Sample = tuple[Tensor, Tensor, Tensor]


def audit(folder: Path, imu: Path) -> dict:
    rows = {}
    for name in EUROC:
        rows[name] = [sha256((p / (name + ".csv")).read_bytes()).hexdigest() for p in (folder, imu)]
    if sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != BANK:
        raise ValueError("Expected complete paired EuRoC reference and IMU files")
    return rows


def align(t: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """Previous-or-equal only. Nearest-neighbour matching can cross the decision time."""
    if any(
        a.ndim != 1
        or a.dtype != np.int64
        or not len(a)
        or np.any(np.abs(np.diff(a) - 5_000_000) > 50_000)
        for a in (t, stamps)
    ):
        raise ValueError("Missing or irregular 200 Hz timestamps")
    last = np.searchsorted(stamps, t, side="right") - 1
    if last.min() < 0 or (t - stamps[last]).max() > 5_050_000:
        raise ValueError("Incomplete instrument coverage")
    return last


def observe(track: Track, signals: Tensor, now: Tensor) -> tuple[Tensor, Tensor]:
    """Only observed vectors, no window stats from the rest of the recording."""
    if signals.shape != (len(track.velocity), 6) or now.min() < HZ or now.max() >= len(signals):
        raise ValueError("Need one second of aligned sensor history")
    v = track.velocity
    velocity = v[now]
    delta = track.position[now] - track.position[now - HZ]
    basic = torch.stack([velocity, delta, velocity - v[now - 30], velocity - delta, v[now - HZ]], 1)
    rot = track.attitude
    # Attitude and measured angular rate are in the original Z-up sensor convention.
    gyro = torch.bmm(rot, signals[:, :3, None]).squeeze(-1)
    accel = torch.bmm(rot, signals[:, 3:, None]).squeeze(-1)
    accel[:, 2] -= 9.81
    # Tilt-rate vector in the horizontal plane and rotation around gravity.
    tilt = torch.stack([gyro[:, 1], gyro[:, 2], gyro[:, 0]], 1)
    force = accel[:, [0, 2, 1]] * accel.new_tensor([1, 1, -1])
    instruments = []
    for lag in (8, 30, 80, 200):
        ids = now[:, None] - torch.arange(lag)
        acc, rates = force[ids], tilt[ids]
        instruments.extend([acc.mean(1), 3 * rates.mean(1), acc.std(1), 3 * rates.std(1)])
    return basic, torch.stack(instruments, 1)


def samples(folder: Path, imu: Path, name: str, stride: int) -> tuple[Sample, dict]:
    if name not in EUROC or stride not in (10, HZ) or (name not in TRAIN and stride != HZ):
        raise ValueError("Only training flights may use overlapping windows")
    raw = (folder / (name + ".csv")).read_bytes()
    track = read(raw)
    times = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, dtype=np.int64, usecols=0)
    path = imu / (name + ".csv")
    stamps = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, usecols=0)
    values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, usecols=range(1, 7))
    if not np.isfinite(values).all():
        raise ValueError("Invalid IMU data")
    last = align(times, stamps)
    now = torch.arange(HZ, len(times) - HZ, stride)
    x, measured = observe(track, torch.from_numpy(values[last]), now)
    targets = track.velocity[now[:, None] + torch.tensor([50, 100, HZ])]
    return (x, measured, targets), dict(
        imu=len(stamps),
        windows=len(x),
        stride=stride,
        oldest_ns=int((times - stamps[last]).max()),
        newest_ns=int((times - stamps[last]).min()),
    )


def stack(data: dict[str, Sample], names: tuple[str, ...]) -> Sample:
    x, sensor, y = zip(*(data[name] for name in names), strict=True)
    return torch.cat(x), torch.cat(sensor), torch.cat(y)


@torch.no_grad()
def representation(base: MotionJEPA, x: Tensor, measured: Tensor) -> tuple[Tensor, Tensor]:
    _, predicted, out = base.forecast(x)
    inputs = torch.cat([predicted, x.flatten(1).asinh(), measured.flatten(1).asinh()], 1)
    return inputs, out[:, :7]


def correction(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 16),
    )


def learn(
    train: Sample, dev: Sample, base: MotionJEPA, instruments: bool
) -> tuple[nn.Module, dict]:
    torch.manual_seed(1243)
    x, sensor, y = train
    v, prior = representation(base, x, sensor if instruments else torch.zeros_like(sensor))
    a, b, target = dev
    z, reference = representation(base, a, b if instruments else torch.zeros_like(b))
    head = correction(v.size(1))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0025)
    best = -1.0
    chosen = {}
    snapshot = None
    epochs = 28
    print(json.dumps(dict(epoch=0, train=len(x), validation=len(a), imu=instruments)), flush=True)
    for epoch in range(1, epochs + 1):
        head.train()
        for ix in torch.randperm(len(x)).split(192):
            residual = head(v[ix])
            scores = prior[ix] + residual[:, :7]
            loss = F.cross_entropy(
                scores, directions(y[ix, -1]), weight=x.new_tensor([1, 1, 1, 2, 2, 1, 1])
            )
            loss = loss + 0.5 * F.smooth_l1_loss(residual[:, 7:], y[ix].flatten(1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            predicted = (reference + head.eval()(z)[:, :7]).argmax(1)
        result = summary(directions(target[:, -1]), directions(a[:, 0]), predicted)
        value = result["accuracy"] + 0.25 * result["macroRecall"]
        row = dict(
            epoch=epoch,
            epochs=epochs,
            imu=instruments,
            one_second=result["accuracy"],
            macro=result["macroRecall"],
        )
        if value > best:
            best, snapshot, chosen = value, deepcopy(head.state_dict()), row
        print(json.dumps(row), flush=True)
    if snapshot is None:
        raise ValueError("No finite development result")
    head.load_state_dict(snapshot)
    return head.eval(), chosen


def stream(base: MotionJEPA, head: nn.Module, batch: Sample, name: str) -> list[dict]:
    x, instrument, target = batch
    candidate = deepcopy(head).eval()
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.005)
    rows = []
    for i in range(len(x)):
        v, prior = representation(base, x[i : i + 1], instrument[i : i + 1])
        scores = prior + candidate(v)[:, :7]
        guess = int(scores.detach().argmax())
        # At the next tick the previous one-second label is available.
        y = directions(target[i : i + 1, -1])
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(scores, y).backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        rows.append(
            dict(
                flight=name, issued=(i + 1) * HZ, feedback=(i + 2) * HZ, guess=guess, actual=int(y)
            )
        )
    return rows


def run(folder: Path, imu: Path, initial: Path, out: Path) -> None:
    torch.set_num_threads(2)
    hashes = audit(folder, imu)
    base = load_shadow(initial, folder)
    out.mkdir(exist_ok=False)
    data, coverage = {}, {}
    for name in EUROC:
        data[name], coverage[name] = samples(folder, imu, name, 10 if name in TRAIN else HZ)
    train, dev = stack(data, TRAIN), stack(data, VALIDATION)
    control, c = learn(train, dev, base, False)
    head, h = learn(train, dev, base, True)
    torch.save(
        dict(
            model=head.state_dict(),
            parent=sha256(initial.read_bytes()).hexdigest(),
            selected=h,
            hashes=hashes,
        ),
        out / "imu.pt",
    )
    x, measured, y = stack(data, TEST)
    v, prior = representation(base, x, measured)
    no_imu, _ = representation(base, x, torch.zeros_like(measured))
    with torch.no_grad():
        guesses = dict(
            jepa=prior.argmax(1),
            control=(prior + control(no_imu)[:, :7]).argmax(1),
            inertial=(prior + head(v)[:, :7]).argmax(1),
        )
    events = [r for name in TEST for r in stream(base, head, data[name], name)]
    guesses["adaptive"] = torch.tensor([e["guess"] for e in events])
    actual, current = directions(y[:, -1]), directions(x[:, 0])
    if len(actual) != 448 or actual.tolist() != [e["actual"] for e in events]:
        raise ValueError("Unexpected evaluation labels")
    scores = {k: summary(actual, current, p) for k, p in guesses.items()}
    for i, row in enumerate(events):
        row.update({k: int(p[i]) for k, p in guesses.items()})
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    report = dict(
        hashes=hashes,
        coverage=coverage,
        scores=scores,
        selected=dict(control=c, imu=h),
        threshold=0.90,
        passed=min(scores[k]["accuracy"] for k in ("inertial", "adaptive")) >= 0.90,
        reference_state=True,
        controller_changed=False,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "imu", "initial", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.folder, args.imu, args.initial, args.out)
