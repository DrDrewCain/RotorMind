"""Route-free transfer study. Score at identical one-second EuRoC endpoints."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diagnose_recorded import read, summary
from .recorded_eval import TEST, TRAIN, VALIDATION
from .train_flight import directions

LEADS = (20, 50, 100, 200)  # samples at 200 Hz


def read_flight(path: Path) -> Tensor:
    """Use only TII measured linear velocities, never gate geometry or control inputs."""
    with path.open() as f:
        columns = f.readline().strip().split(",")
        required = ["elapsed_time", *["drone_velocity_linear_" + axis for axis in "xyz"]]
        if any(columns.count(k) != 1 for k in required):
            raise ValueError("Invalid flight table")
        data = np.loadtxt(f, delimiter=",", usecols=[columns.index(k) for k in required], ndmin=2)
    if (
        len(data) < 1003
        or not np.isfinite(data).all()
        or not np.allclose(np.diff(data[:, 0]), 0.002, atol=1e-6)
    ):
        raise ValueError("Expected complete 500 Hz observations")
    # Zero-order hold, such that even the last history sample predates or equals issue time.
    idx = np.arange(0, len(data) * 2, 5) // 2
    return torch.tensor(data[idx][:, [1, 3, 2]], dtype=torch.float32) * torch.tensor([1, 1, -1])


def nano_segments(path: Path) -> list[Tensor]:
    """Backwards differences avoid the supplied centred velocity smoother."""
    with path.open() as f:
        columns = f.readline().strip().split(",")
        required = ["t", "px", "py", "pz"]
        if any(columns.count(k) != 1 for k in required):
            raise ValueError("Missing NanoBench positions")
        data = np.loadtxt(f, delimiter=",", usecols=[columns.index(k) for k in required], ndmin=2)
    dt = np.diff(data[:, 0])
    if not np.isfinite(data).all() or (dt <= 0).any():
        raise ValueError("Invalid NanoBench time or position")
    result = []
    # One second of history and one second of future must share a contiguous clock.
    boundaries = np.flatnonzero(np.abs(dt - 0.01) > 0.0001) + 1
    for seg in np.split(data, boundaries):
        if len(seg) < 204:
            continue
        velocity = (seg[3:, 1:] - seg[:-3, 1:]) / (seg[3:, 0:1] - seg[:-3, 0:1])
        v = torch.tensor(velocity[:, [0, 2, 1]], dtype=torch.float32) * torch.tensor([1, 1, -1])
        result.append(v.repeat_interleave(2, dim=0))
    return result


def samples(
    v: Tensor, stride: int, context: bool = False, displacement: bool = False
) -> tuple[Tensor, Tensor]:
    if stride <= 0 or v.ndim != 2 or v.shape[1] != 3 or len(v) < 401 or not v.isfinite().all():
        raise ValueError("Invalid history")
    now = torch.arange(200, len(v) - 200, stride)
    lag = torch.arange(0, 201, 10)
    if context:
        lag = torch.cat((lag, torch.arange(240, 801, 40)))
    x = v[(now[:, None] - lag).clamp_min(0)]
    if displacement:
        # Each segment starts from scratch. No absolute position, map or route.
        p = (v.double().cumsum(0) / 200).to(v.dtype)
        horizon = torch.tensor([2, 5, 10, 20, 40])
        delta = p[now, None] - p[(now[:, None] - horizon * 200).clamp_min(0)]
        rates = delta / horizon[None, :, None]
        height = p[:, 1]
        floor = height.cummin(0).values
        ceiling = height.cummax(0).values
        offsets = v.new_zeros(len(now), 2, 3)
        offsets[:, :, 1] = torch.stack((height - floor, height - ceiling), 1)[now].tanh()
        x = torch.cat([x, rates, offsets], 1)
    return x, v[now[:, None] + torch.tensor(LEADS)]


def maneuvers(history: Tensor, future: Tensor) -> Tensor:
    """Training labels only. Continue, brake, turn, climb, descend, hold."""
    current = history[:, :1, [0, 2]]
    horizontal = future[:, :, [0, 2]]
    speed = current.norm(dim=-1)
    projected = horizontal.norm(dim=-1)
    turning = (speed >= 0.25) & (F.cosine_similarity(current, horizontal, dim=-1) < 0.7)
    vertical = future[:, :, 1]
    result = (projected < 0.65 * speed).long()
    result = torch.where(turning, 2, result)
    result = torch.where(vertical.abs() > projected, 3 + (vertical < 0).long(), result)
    return torch.where((projected < 0.25) & (vertical.abs() < 0.25), 5, result)


class Forecast(nn.Module):
    """Each horizon predicts a direction distribution and velocity from the same latent."""

    def __init__(
        self, maneuver: bool = False, context: bool = False, displacement: bool = False
    ) -> None:
        super().__init__()
        self.context = context
        self.displacement = displacement
        self.velocity_count = 36 if context else 21
        width = (2 * self.velocity_count - 1) * 3 + (21 if displacement else 0)
        self.encoder = nn.Sequential(
            nn.Linear(width, 128), nn.SiLU(), nn.Dropout(0.12), nn.Linear(128, 64), nn.SiLU()
        )
        self.direction = nn.Linear(64, 28)
        self.velocity = nn.Linear(64, 12)
        self.maneuver = nn.Linear(64, 24) if maneuver else None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        direction, velocity, _ = self.predict(x)
        return direction, velocity

    def predict(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        h = self.encoder(torch.cat([x, -5 * x[:, : self.velocity_count].diff(dim=1)], 1).flatten(1))
        aux = self.maneuver(h).view(-1, 4, 6) if self.maneuver is not None else None
        return self.direction(h).view(-1, 4, 7), self.velocity(h).view(-1, 4, 3), aux


def balance_weights(labels: Tensor) -> Tensor:
    """Temper inverse frequencies from training windows. No validation support counts."""
    counts = torch.bincount(labels.flatten(), minlength=7).float()
    weights = counts.clamp_min(1).rsqrt()
    return weights / weights[labels].mean()


def rotate(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    angle = torch.rand(len(x), 1) * torch.pi * 2
    c, s = angle.cos(), angle.sin()

    def turn(v: Tensor) -> Tensor:
        a, b, d = v.unbind(-1)
        return torch.stack([a * c - d * s, b, a * s + d * c], -1)

    return turn(x), turn(y)


def batch(
    tracks: list[Tensor], stride: int, context: bool = False, displacement: bool = False
) -> tuple[Tensor, Tensor]:
    pairs = [samples(t, stride, context, displacement) for t in tracks]
    return torch.cat([x for x, _ in pairs]), torch.cat([y for _, y in pairs])


def compass(net: nn.Module, x: Tensor) -> Tensor:
    """Average rotations and reflections after reversing each class permutation."""
    axes = torch.eye(3, device=x.device, dtype=x.dtype)
    basis = torch.cat((axes[:1] * 0, torch.stack((axes, -axes), dim=1).flatten(0, 1)))
    votes = []
    for order in ([0, 1, 2], [2, 1, 0]):
        for i in (-1, 1):
            for j in (-1, 1):
                scale = x.new_tensor([i, 1, j])
                orderback = directions(basis[:, order] * scale)
                logits = net(x[:, :, order] * scale)[0]
                votes.append(logits[:, :, orderback].softmax(-1))
    return torch.stack(votes).mean(0)


@torch.no_grad()
def evaluate(net: Forecast, xy: tuple[Tensor, Tensor]) -> dict:
    x, y = xy
    net.eval()
    scores = compass(net, x) if net.context else net(x)[0]
    preds = scores.argmax(-1)
    return {
        str(ms * 5): summary(directions(y[:, j]), directions(x[:, 0]), preds[:, j])
        for j, ms in enumerate(LEADS)
    }


def nano_bank(folder: Path, excluded: set[str]) -> tuple[list[Tensor], dict[str, str], list[str]]:
    segments: list[Tensor] = []
    names: dict[str, str] = {}
    duplicates: list[str] = []
    for path in sorted(folder.glob("*.csv")):
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in excluded:
            raise ValueError("Duplicate flight or split overlap")
        if digest in names.values():
            duplicates.append(path.name)
            continue
        parts = nano_segments(path)
        if parts:
            names["nanobench/" + path.name] = digest
            segments.extend(parts)
    if not segments:
        raise ValueError("No contiguous NanoBench flights")
    return segments, names, duplicates


def replay(net: Forecast, folder: Path, excluded: set[str]) -> dict:
    """Only replay unseen recordings, once per second, without fitting or updating."""
    tracks, names, duplicates = nano_bank(folder, excluded)
    x, y = batch(tracks, 200, net.context, net.displacement)
    current = directions(x[:, 0])
    return dict(
        flights=len(names),
        hashes=names,
        skippedDuplicates=duplicates,
        oneSecond=evaluate(net, (x, y))["1000"],
        persistence=summary(directions(y[:, -1]), current, current),
    )


def replay_checkpoint(run: Path, folder: Path) -> dict:
    torch.set_num_threads(2)
    meta = json.loads((run / "metrics.json").read_bytes())
    record = torch.load(run / "forecast.pt", weights_only=True, map_location="cpu")
    if record["epoch"] != meta["epoch"]:
        raise ValueError("Checkpoint epoch mismatch")
    model = Forecast(
        maneuver=meta.get("maneuver", False),
        context=meta.get("context", False),
        displacement=meta.get("displacement", False),
    )
    model.load_state_dict(record["model"])
    if not all(t.isfinite().all() for t in model.state_dict().values()):
        raise ValueError("Invalid weights")
    return replay(model, folder, set(meta["hashes"].values()))


def train(
    root: Path,
    out: Path,
    extra: Path | None,
    epochs: int,
    seed: int = 183,
    nano: Path | None = None,
    maneuver: bool = False,
    context: bool = False,
    balanced: bool = False,
    displacement: bool = False,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    if epochs < 1:
        raise ValueError("An epoch is required")
    out.mkdir(exist_ok=False)
    raw = {k: read((root / (k + ".csv")).read_bytes()) for k in TRAIN + VALIDATION + TEST}
    hashes = {k: v.digest for k, v in raw.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate flight")

    def data(names: tuple[str, ...], stride: int = 200) -> tuple[Tensor, Tensor]:
        return batch([raw[k].velocity for k in names], stride, context, displacement)

    x, y = data(TRAIN, 10)
    val = data(VALIDATION)
    added = []
    if extra is not None:
        for path in sorted(extra.glob("*/*_500hz_freq_sync.csv")):
            if path.parent.name not in ("autonomous", "piloted"):
                continue
            digest = sha256(path.read_bytes()).hexdigest()
            if digest in hashes.values():
                raise ValueError("Duplicate flight")
            hashes[str(path.relative_to(extra))] = digest
            added.append(read_flight(path))
        if not added:
            raise ValueError("No flight files")
    nano_count = 0
    duplicates: list[str] = []
    if nano is not None:
        segments, additional, duplicates = nano_bank(nano, set(hashes.values()))
        added.extend(segments)
        hashes.update(additional)
        nano_count = len(additional)
    rest = batch(added, 10, context, displacement) if added else None
    print(
        json.dumps(
            dict(
                epoch=0,
                train=len(x) + (len(rest[0]) if rest else 0),
                validation=len(val[0]),
                extra=len(hashes) - len(raw),
            )
        ),
        flush=True,
    )
    weights = torch.tensor([1.0, 1.0, 1.0, 1.8, 1.8, 1.0, 1.0])
    if balanced:
        weights = balance_weights(directions(y.flatten(0, 1)))
        # Random heading augmentation makes the four horizontal classes exchangeable.
        weights[[1, 2, 5, 6]] = weights[[1, 2, 5, 6]].mean()
    net = Forecast(maneuver=maneuver, context=context, displacement=displacement)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    best = -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        # Same number of updates in each arm. Draw one in three examples from new flights.
        for idx in torch.randperm(len(x)).split(192):
            u, v = x[idx], y[idx]
            if rest:
                j = torch.randint(len(rest[0]), (len(idx) // 3,))
                u[: len(j)], v[: len(j)] = rest[0][j], rest[1][j]
            u, v = rotate(u, v)
            logits, vel, aux = net.predict(u)
            labels = directions(v.flatten(0, 1)).reshape(-1, 4)
            loss = F.cross_entropy(
                logits.transpose(1, 2),
                labels,
                reduction="none",
                weight=weights,
            )
            loss = (loss * torch.tensor([0.15, 0.2, 0.35, 1.0])).mean() + 0.35 * F.smooth_l1_loss(
                vel, v
            )
            if aux is not None:
                loss = loss + 0.25 * F.cross_entropy(aux.transpose(1, 2), maneuvers(u, v))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        scores = evaluate(net, val)
        primary = scores["1000"]
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    epochs=epochs,
                    one_second=primary["accuracy"],
                    quarter_second=scores["250"]["accuracy"],
                )
            ),
            flush=True,
        )
        score = primary["accuracy"] + 0.15 * primary["macroRecall"]
        if score > best:
            torch.save(dict(model=net.state_dict(), epoch=epoch), out / "forecast.pt")
            best = score
    record = torch.load(out / "forecast.pt", weights_only=True)
    net.load_state_dict(record["model"])
    result = dict(
        seed=seed,
        balanced=balanced,
        lossWeights=weights.tolist(),
        maneuver=maneuver,
        context=context,
        displacement=displacement,
        epoch=record["epoch"],
        hashes=hashes,
        train=list(TRAIN),
        extraFlights=len(hashes) - len(raw),
        nanoFlights=nano_count,
        skippedDuplicates=duplicates,
        segments=len(added),
        extraRows200Hz=sum(len(t) for t in added),
        extraWindows=len(rest[0]) if rest else 0,
        validation=evaluate(net, val),
        test=evaluate(net, data(TEST)),
        flights={name: evaluate(net, data((name,)))["1000"] for name in TEST},
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=183)
    parser.add_argument(
        "--nanobench", type=Path, help="Directory of public NanoBench recording CSVs"
    )
    parser.add_argument(
        "--maneuver", action="store_true", help="Train a heading-invariant maneuver head"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Read a completed run instead of training, score unseen --nanobench files into a new JSON file",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Use four seconds of past velocities and eight heading votes",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Weight rare directions by inverse square root of training frequency",
    )
    parser.add_argument(
        "--displacement",
        action="store_true",
        help="Add causal displacement and relative altitude history",
    )
    args = parser.parse_args()
    if args.replay:
        if (
            args.nanobench is None
            or args.extra is not None
            or args.maneuver
            or args.context
            or args.balanced
            or args.displacement
        ):
            parser.error("Replay requires only a run directory, output file and --nanobench")
        result = replay_checkpoint(args.root, args.nanobench)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    else:
        train(
            args.root,
            args.out,
            args.extra,
            args.epochs,
            args.seed,
            args.nanobench,
            args.maneuver,
            args.context,
            args.balanced,
            args.displacement,
        )
