"""Compare equal-budget uniform and maneuver-balanced flight training."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import torch
from torch import Tensor

from .inertial_stream import collect
from .instrument_motion import encode, fit
from .px4_instruments import bank, keys
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-exposure.json"
QUOTAS = (64, 64, 32)


def strata(series: Tensor) -> tuple[Tensor, Tensor]:
    """Indices for sampling only. Never supply future motion to the encoder."""
    if series.shape != (len(series), 41, 6) or not series.isfinite().all():
        raise ValueError("Expected complete training trajectories")
    v = series[:, 20:, :3]
    path = directions(v.flatten(0, 1)).reshape(-1, 21)
    late = (path[:, :11] != path[:, -1:]).all(1)
    fast = (v[:, -1] - v[:, 0]).norm(dim=1) > 0.5
    return torch.where(late & fast)[0], torch.where(late & (path[:, -1] == 3))[0]


def sample_batch(
    pools: list[tuple[Tensor, Tensor]], sizes: list[int], focused: bool, g: torch.Generator
) -> list[Tensor]:
    indices = []
    for n, (fast, climb), size in zip(QUOTAS, pools, sizes, strict=True):
        if min(len(fast), len(climb), size) < 1:
            raise ValueError("Insufficient training support")
        q = n // 8
        ix = torch.randint(size, (n - 2 * q,), generator=g)
        for pool in (fast, climb):
            draw = torch.randint(len(pool) if focused else size, (q,), generator=g)
            ix = torch.cat([ix, pool[draw] if focused else draw])
        indices.append(ix)
    return indices


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    torch.set_num_threads(2)
    net, _ = load_inputs(root)
    streams, audit = collect(root)
    px4, receipt = bank(root, streams)
    prints = out / "training.keys"
    prints.write_bytes(b"".join(sorted(keys(px4))))
    windows = [streams[k].data for k in ("train", "extra")] + [px4]
    groups = [(encode(w, net), w) for w in windows]
    pools = [strata(w.series) for w in windows]
    sizes = [len(w.series) for w in windows]
    dev = streams["dev"].data
    validation = (encode(dev, net), dev)
    save(
        out,
        "training",
        dict(
            sources=audit,
            px4=receipt,
            keys=digest(prints),
            windows=sizes,
            quotas=QUOTAS,
            support=[dict(lateFast=len(x), lateClimb=len(y)) for x, y in pools],
        ),
    )
    models = {}
    for arm in ("control", "focused"):
        sampler = partial(sample_batch, pools, sizes, arm == "focused")
        model = fit("rotor", groups, validation, label=arm, sample=sampler)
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
