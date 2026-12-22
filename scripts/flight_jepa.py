"""Route-free one-second motion forecasting with a future embedding target."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.world.jepa import Encoder, Predictor, effective_rank, ema_update, frozen_copy
from .diagnose_recorded import summary
from .flight_history import recorded
from .forecast_transfer import nano_bank, read_flight, rotate
from .recorded_eval import TEST, TRAIN, VALIDATION
from .train_flight import directions, routes

Batch = tuple[Tensor, Tensor]
LATENT = 32


def observation(previous: Tensor, now: Tensor) -> Tensor:
    """One live interval. Position enters only as a difference."""
    v = now[..., 3:6]
    delta = now[..., :3] - previous[..., :3]
    return torch.stack((v, delta, v - now[..., 6:9], v - delta, previous[..., 3:6]), -2)


def examples(rows: Tensor) -> Batch:
    if rows.ndim != 2 or rows.shape[1] != 9 or len(rows) < 3 or not rows.isfinite().all():
        raise ValueError("Expected at least three contiguous live observations")
    intervals = observation(rows[:-1], rows[1:])
    return intervals[:-1], intervals[1:]


def stack_examples(tracks: Iterable[Tensor]) -> Batch:
    pairs = [examples(t) for t in tracks]
    if not pairs:
        raise ValueError("No motion windows")
    return torch.cat([x for x, _ in pairs]), torch.cat([y for _, y in pairs])


def from_velocity(velocity: Tensor, stride: int) -> Batch:
    """Causal integration for external recordings with no live position fields."""
    if (
        stride < 1
        or velocity.ndim != 2
        or velocity.shape[1] != 3
        or len(velocity) < 401
        or not velocity.isfinite().all()
    ):
        raise ValueError("Expected a complete, finite 200 Hz segment")
    p = (velocity.double().cumsum(0) / 200).float()
    now = torch.arange(200, len(p) - 200, stride)

    def rows(t: Tensor) -> Tensor:
        return torch.cat([p[t], velocity[t], velocity[(t - 30).clamp_min(0)]], 1)

    return observation(rows(now - 200), rows(now)), observation(rows(now), rows(now + 200))


class MotionJEPA(nn.Module):
    """One encoder, a residual latent predictor and two sparsely selected readouts."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder(12, LATENT, 64)
        self.predictor = Predictor(LATENT, 3, 64)
        self.experts = nn.ModuleList([nn.Linear(LATENT, 10) for _ in range(2)])

    def forecast(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = self.encoder(x[:, :4].flatten(1))
        # The conditioning signal is observed velocity at the previous instant.
        future = self.predictor(z, x[:, 4])
        output = x.new_empty(len(x), 10)
        for expert, ids in zip(self.experts, routes(x[:, 0]), strict=True):
            if len(ids):
                output[ids] = expert(future[ids])
        return z, future, output

    def forward(self, x: Tensor) -> Tensor:
        return self.forecast(x)[2][:, :7]


def alignment(future: Tensor, target: Tensor, centered: bool) -> Tensor:
    """Compare embeddings across a training minibatch. Inference needs no batch statistics."""
    if centered and len(future) > 1:
        future = future - future.mean(0)
        target = target - target.mean(0)
    return (1 - F.cosine_similarity(future, target)).mean()


def objective(
    model: MotionJEPA,
    teacher: nn.Module,
    x: Tensor,
    y: Tensor,
    weight: float,
    centered: bool = False,
) -> Tensor:
    z, future, out = model.forecast(x)
    v = y[:, 0]
    loss = F.cross_entropy(
        out[:, :7], directions(v), weight=x.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1])
    )
    loss = loss + 0.35 * F.smooth_l1_loss(out[:, 7:], v)
    # Same variance floor and auxiliary velocity supervision in all arms.
    loss = loss + 0.1 * F.relu(0.5 - z.std(0, correction=0)).mean()
    if weight:
        with torch.no_grad():
            target = teacher(y[:, :4].flatten(1))
        loss = loss + weight * alignment(future, target, centered)
    return loss


@torch.no_grad()
def assess(model: MotionJEPA, teacher: nn.Module, pair: Batch) -> dict:
    x, y = pair
    model.eval()
    z, future, out = model.forecast(x)
    target = teacher(y[:, :4].flatten(1))
    result = summary(directions(y[:, 0]), directions(x[:, 0]), out[:, :7].argmax(1))
    result.update(
        rank=effective_rank(z),
        futureRank=effective_rank(future),
        cosine=float(F.cosine_similarity(future, target).mean()),
        shiftedCosine=float(F.cosine_similarity(future, target.roll(len(x) // 2, 0)).mean()),
        persistenceCosine=float(F.cosine_similarity(z, target).mean()),
    )
    return result


def velocity_batch(tracks: Iterable[Tensor], stride: int) -> Batch:
    pairs = [from_velocity(t, stride) for t in tracks]
    if not pairs or not sum(len(a) for a, b in pairs):
        raise ValueError("No contiguous external flights")
    return torch.cat([a for a, b in pairs]), torch.cat([b for a, b in pairs])


def load_shadow(path: Path, recordings: Path) -> MotionJEPA:
    """Allow comparison only on the exact disjoint recordings used for the offline test."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    hashes = saved["hashes"]
    if (
        not 0 < saved["weight"] <= 10
        or not set(TRAIN + VALIDATION + TEST).issubset(hashes)
        or len(hashes) != len(set(hashes.values()))
    ):
        raise ValueError("Missing JEPA supervision or overlapping flight data")
    for name in TEST:
        if sha256((recordings / (name + ".csv")).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("Unexpected shadow recording")
    net = MotionJEPA()
    net.load_state_dict(saved["model"])
    if not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("Invalid motion checkpoint")
    return net.eval().requires_grad_(False)


def run(
    root: Path,
    output: Path,
    extra: Path,
    nano: Path,
    seed: int,
    epochs: int,
    weight: float,
    centered: bool = False,
) -> None:
    if epochs < 1 or not 0 <= weight <= 10:
        raise ValueError("Bad training configuration")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    output.mkdir(exist_ok=False)
    hashes = {
        k: sha256((root / (k + ".csv")).read_bytes()).hexdigest() for k in TRAIN + VALIDATION + TEST
    }
    paths = [
        p
        for p in sorted(extra.glob("*/*_500hz_freq_sync.csv"))
        if p.parent.name in ("autonomous", "piloted")
    ]
    hashes.update({str(p.relative_to(extra)): sha256(p.read_bytes()).hexdigest() for p in paths})
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate flight or overlapping splits")
    x, y = stack_examples(recorded(root, TRAIN, 10))
    dev = stack_examples(recorded(root, VALIDATION, 200))
    u, v = velocity_batch(map(read_flight, paths), 10)
    print(json.dumps(dict(epoch=0, train=len(x) + len(u), validation=len(dev[0]))), flush=True)
    model = MotionJEPA()
    teacher = frozen_copy(model.encoder).eval()
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for i in torch.randperm(len(x)).split(192):
            a, b = x[i], y[i]
            j = torch.randint(len(u), (len(i) // 3,))
            a[: len(j)], b[: len(j)] = u[j], v[j]
            a, b = rotate(a, b)
            loss = objective(model, teacher, a, b, weight, centered)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optim.step()
            ema_update(teacher, model.encoder, 0.99)
        scores = assess(model, teacher, dev)
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    epochs=epochs,
                    one_second=scores["accuracy"],
                    macro=scores["macroRecall"],
                    rank=scores["rank"],
                )
            ),
            flush=True,
        )
        score = scores["accuracy"] + 0.15 * scores["macroRecall"]
        if score > best:
            best = score
            torch.save(
                dict(
                    model=model.state_dict(),
                    teacher=teacher.state_dict(),
                    epoch=epoch,
                    hashes=hashes,
                    weight=weight,
                    centered=centered,
                    seed=seed,
                ),
                output / "motion.pt",
            )
    checkpoint = torch.load(output / "motion.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    teacher.load_state_dict(checkpoint["teacher"])
    test = stack_examples(recorded(root, TEST, 200))
    external, names, skipped = nano_bank(nano, set(hashes.values()))
    evaluation = dict(
        weight=weight,
        centered=centered,
        seed=seed,
        epochs=epochs,
        selected=checkpoint["epoch"],
        hashes=hashes,
        parameters=sum(p.numel() for p in model.parameters()),
        validation=assess(model, teacher, dev),
        test=assess(model, teacher, test),
        external=assess(model, teacher, velocity_batch(external, 200)),
        externalHashes=names,
        duplicatesSkipped=skipped,
    )
    (output / "metrics.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "extra", "nano"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=183)
    parser.add_argument(
        "--centered", action="store_true", help="Subtract batch means in the training loss"
    )
    run(**vars(parser.parse_args()))
