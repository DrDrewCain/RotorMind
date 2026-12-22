"""Train the features of a bounded per-aircraft online gradient update."""

from __future__ import annotations
import argparse
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from typing import NamedTuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .diagnose_recorded import summary
from .flight_dynamics import Dynamics
from .flight_recall import report
from .inertial_stream import Stream, collect
from .recorded_words import digest
from .trajectory_memory import load_inputs, LATENT
from .turn_trial import save
from .world_adapter import fingerprint
from .instrument_motion import AXES, EPOCHS, STEPS, Forecast, Signals, encode, loss
from .motion_experts import SEED
from .train_flight import directions

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-update.json"
STEPS_PER_CLIP = 16
FEATURES = 24


def segments(ids: list[str]) -> Iterator[tuple[int, int]]:
    seen = set()
    start = 0
    for name, items in groupby(ids):
        if not name or name in seen:
            raise ValueError("Missing or interleaved recording")
        seen.add(name)
        end = start + sum(1 for _ in items)
        yield start, end
        start = end


def clips(ids: list[str]) -> Tensor:
    """Training origins are 50 ms apart. Make overlapping clips of 1 Hz forecasts."""
    offsets = torch.arange(STEPS_PER_CLIP) * 20
    length = int(offsets[-1]) + 1
    parts = [
        torch.arange(a, b - length + 1)[:, None] + offsets
        for a, b in segments(ids)
        if b - a >= length
    ]
    if not parts:
        raise ValueError("No uninterrupted training clip")
    return torch.cat(parts)


def past_outcomes(series: Tensor) -> Tensor:
    """Recover the earlier forecast's four outcomes exclusively from the observed prefix."""
    h = series[:, :21, :3]
    if h.shape != (len(h), 21, 3) or not h.isfinite().all():
        raise ValueError("Incomplete motion history")
    return directions(h[:, 5::5].flatten(0, 1)).view(-1, 4)


def advance(
    weights: Tensor, previous: Tensor, prior_keys: Tensor, truth: Tensor, base: Tensor, keys: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply one completed gradient and score the current observations."""
    error = F.one_hot(truth, 7) - previous.softmax(-1)
    step = prior_keys.transpose(1, 2) @ error.transpose(1, 2)
    weights = 0.94 * weights + 0.55 * step
    delta = (keys @ weights).transpose(1, 2).clamp(-2.0, 2.0)
    return weights, base + delta


def update(base: Tensor, keys: Tensor, observed: Tensor) -> Tensor:
    """Unroll one stream per batch element, updating fast weights before each prediction."""
    n, t = base.shape[:2]
    if (
        not t
        or base.shape != (n, t, 4, 7)
        or keys.shape != (n, t, 7, FEATURES)
        or observed.shape != (n, t, 4)
        or observed.dtype != torch.long
        or not base.isfinite().all()
        or not keys.isfinite().all()
        or (observed < 0).any()
        or (observed >= 7).any()
    ):
        raise ValueError("Bad motion or feedback shape")
    weights = base.new_zeros(n, FEATURES, 4)
    out = [base[:, 0]]
    for i in range(1, t):
        weights, score = advance(
            weights, out[-1], keys[:, i - 1], observed[:, i], base[:, i], keys[:, i]
        )
        out.append(score)
    return torch.stack(out, 1)


def replay(base: Tensor, keys: Tensor, observed: Tensor, ids: list[str]) -> Tensor:
    if not ids or any(len(t) != len(ids) for t in (base, keys, observed)):
        raise ValueError("Unaligned streams")
    return torch.cat(
        [update(base[None, a:b], keys[None, a:b], observed[None, a:b])[0] for a, b in segments(ids)]
    )


class Learner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = Forecast("rotor")
        self.key = nn.Sequential(
            nn.Linear(50 + 60 + 4 + 3, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, FEATURES)
        )

    def keys(self, x: Signals, logits: Tensor) -> Tensor:
        v = AXES[:, 1]
        axes = torch.stack([v, v.abs(), AXES.norm(dim=1)], 1).expand(len(x.now), -1, -1)
        inputs = torch.cat([x.motion, x.imu, logits.transpose(1, 2), axes], 2)
        return F.normalize(self.key(inputs), dim=2)


class Examples(NamedTuple):
    x: Signals
    observed: Tensor
    velocity: Tensor
    motor: Tensor
    indices: Tensor


def examples(g: Stream, net: Dynamics) -> Examples:
    w = g.data
    idx = clips(g.flights)
    v = w.series[:, 20::5, :3]
    obs = past_outcomes(w.series)
    if not torch.equal(w.series[idx[:, 1:], 5:21:5, :3], v[idx[:, :-1], 1:]):
        raise ValueError("Training feedback did not mature at the next issue")
    return Examples(encode(w, net), obs, v, w.rpm, idx)


def fit(groups: list[Examples], dev: Stream, net: Dynamics, adaptive: bool) -> Learner:
    if len(groups) != 2:
        raise ValueError("Both training sources required")
    arm = "learned" if adaptive else "control"
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Learner()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    xdev = encode(dev.data, net)
    actual = directions(dev.data.series[:, -1, :3])
    obs = past_outcomes(dev.data.series)
    report(
        arm=arm, epoch=0, seed=SEED, train=sum(len(g.indices) for g in groups), validation=len(obs)
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for _ in range(STEPS):
            selection = [
                g.indices[torch.randint(len(g.indices), (5,), generator=rng)].flatten()
                for g in groups
            ]
            pairs = list(zip(groups, selection, strict=True))
            x = Signals(
                *(torch.cat([g.x[j][i] for g, i in pairs]) for j in range(len(Signals._fields)))
            )
            v = torch.cat([g.velocity[i] for g, i in pairs])
            motor = torch.cat([g.motor[i] for g, i in pairs])
            p = model.model(x)
            cost = loss(p, v, motor, True)
            if adaptive:
                history = torch.cat([g.observed[i] for g, i in pairs]).view(-1, STEPS_PER_CLIP, 4)
                keys = model.keys(x, p.logits).view(-1, STEPS_PER_CLIP, 7, FEATURES)
                online = update(p.logits.reshape(-1, STEPS_PER_CLIP, 4, 7), keys, history)
                cost = 0.5 * (cost + loss(p._replace(logits=online.flatten(0, 1)), v, motor, True))
            opt.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            z = model.model(xdev).logits
            if adaptive:
                z = replay(z, model.keys(xdev, z), obs, dev.flights)
            scores = summary(actual, directions(xdev.now), z[:, -1].argmax(1))
            report(
                arm=arm,
                epoch=epoch,
                epochs=EPOCHS,
                one_second=scores["accuracy"],
                macro=scores["macroRecall"],
            )
    return model


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    net, _ = load_inputs(root)
    streams, audit = collect(root)
    groups = [examples(streams[k], net) for k in ("train", "extra")]
    save(
        out,
        "training",
        dict(
            sources=audit,
            clips=[len(g.indices) for g in groups],
            windows=[len(g.observed) for g in groups],
        ),
    )
    models = {}
    for arm in ("control", "learned"):
        model = fit(groups, streams["dev"], net, arm == "learned")
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        models[arm] = dict(hash=fingerprint(model), sha=digest(path))
    if fingerprint(net) != LATENT:
        raise ValueError("Changed encoder")
    save(
        out,
        "checkpoints",
        dict(
            models=models,
            encoder=LATENT,
            training=digest(out / "training.json"),
            policy=digest(SPEC),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train(args.root, args.out)
