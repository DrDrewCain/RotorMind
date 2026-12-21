"""Learn signed velocity comparisons across four forecast horizons."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .inertial_stream import collect
from .instrument_motion import AXES, Forecast, Prediction, Signals, encode, fit, loss
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-competition.json"


def margins(v: Tensor) -> Tensor:
    if v.shape[-1:] != (3,) or not v.is_floating_point() or not v.isfinite().all():
        raise ValueError("Expected finite 3D velocities")
    scores = v @ AXES.to(v).T
    scores[..., 0] = 0.25
    return scores.unsqueeze(-1) - scores.unsqueeze(-2)


def beats(v: Tensor) -> Tensor:
    delta = margins(v)
    # The first axis wins ties. Exactly 0.25 m/s counts as motion.
    priority = v.new_tensor([6, 0, 1, 2, 3, 4, 5])
    return (delta > 0) | ((delta == 0) & (priority[:, None] < priority[None, :]))


def mechanisms(now: Tensor, final: Tensor) -> dict[str, int]:
    """Outcome audit only. Isolate each component of a change in dominant direction."""
    if (
        now.shape != final.shape
        or now.ndim != 2
        or now.shape[1] != 3
        or not (now.isfinite() & final.isfinite()).all()
    ):
        raise ValueError("Expected matching pairs of finite velocities")
    new = (directions(now) != 3) & (directions(final) == 3)
    vertical = now.clone()
    vertical[:, 1] = final[:, 1]
    side = final.clone()
    side[:, 1] = now[:, 1]
    a = directions(vertical) == 3
    b = directions(side) == 3
    return dict(
        new=int(new.sum()),
        rising=int((new & (now[:, 1] > 0)).sum()),
        aboveThreshold=int((new & (now[:, 1] >= 0.25)).sum()),
        verticalOnly=int((new & a & ~b).sum()),
        horizontalOnly=int((new & ~a & b).sum()),
        either=int((new & a & b).sum()),
        both=int((new & ~a & ~b).sum()),
    )


class Competition(Forecast):
    def __init__(self, arm: str, motion_width: int, *, supervised: bool):
        super().__init__(arm, motion_width)
        self.supervised = supervised
        self.pairs = nn.Sequential(nn.Linear(96, 48), nn.Unflatten(-1, (2, 24)))
        self.offset = nn.Linear(1, 24, bias=False)
        self.out = nn.Linear(24, 4, bias=False)

    def compare(self, x: Signals) -> tuple[Prediction, Tensor]:
        joint, z = self.represent(x)
        left, right = self.pairs(joint).unbind(2)
        d = self.offset(margins(x.now).asinh().unsqueeze(-1))
        evidence = self.out(F.silu(left[:, :, None] + right[:, None] + d)).movedim(-1, 1)
        return self.heads(x, joint, z), evidence - evidence.transpose(-1, -2)

    @staticmethod
    def combine(base: Prediction, pairs: Tensor) -> Prediction:
        # Diagonal contributes the same constant to all seven logits.
        return base._replace(logits=base.logits + F.logsigmoid(pairs).sum(-1) / 3)

    def forward(self, x: Signals) -> Prediction:
        return self.combine(*self.compare(x))

    def training_loss(
        self,
        x: Signals,
        v: Tensor,
        rpm: Tensor,
        motor: bool,
        train_shift: Tensor | None,
        *,
        target: Tensor | None = None,
    ) -> Tensor:
        base, pairs = self.compare(x)
        value = loss(self.combine(base, pairs), v, rpm, motor, train_shift)
        if not self.supervised:
            return value
        i, j = torch.triu_indices(7, 7, offset=1, device=v.device)
        target = beats(v[:, 1:])[..., i, j].float()
        return value + 0.5 * F.binary_cross_entropy_with_logits(pairs[..., i, j], target)


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    torch.set_num_threads(2)
    net, _ = load_inputs(root)
    streams, audit = collect(root)
    groups = []
    for k in ("train", "extra"):
        w = streams[k].data
        groups.append((encode(w, net), w))
    dev = streams["dev"].data
    validation = (encode(dev, net), dev)
    save(out, "training", dict(sources=audit, windows=[len(x.now) for x, _ in groups]))
    models = {}
    for arm in ("control", "ranked"):
        builder = partial(Competition, supervised=arm == "ranked")
        model = fit("rotor", groups, validation, label=arm, build=builder)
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
