"""Roll a signed inertial forecast through four predicted latent states."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.world.jepa import Predictor
from .flight_dynamics import Dynamics, inputs
from .inertial_stream import collect
from .instrument_motion import Forecast, Prediction, Signals, encode, fit, loss
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-rollout.json"


@torch.no_grad()
def future_targets(series: Tensor, net: Dynamics) -> Tensor:
    """Shift the one-second encoder window by 5, 10, 15 and 20 ticks at training only."""
    if net.training or series.shape != (len(series), 41, 6) or not series.isfinite().all():
        raise ValueError("Expected a fixed teacher and complete training tracks")
    shifts = torch.arange(5, 21, 5)[:, None] + torch.arange(21)
    return torch.cat([net.encoder(inputs(h[:, shifts])) for h in series.split(512)])


class Rollout(Forecast):
    def __init__(self, arm: str = "rotor", motion_width: int = 50, *, supervise: bool) -> None:
        super().__init__(arm, motion_width)
        self.supervise = supervise
        self.step = Predictor(64, 48, 96)
        self.query = nn.Linear(96, 32, bias=False)
        self.key = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32, bias=False))

    def forecast(self, x: Signals) -> tuple[Prediction, Tensor]:
        joint, context = self.represent(x)
        pred = self.heads(x, joint, context)
        z = x.latent
        states = []
        for _ in range(4):
            z = self.step(z, context)
            states.append(z)
        path = torch.stack(states, 1)
        residual = self.key(path) @ self.query(joint).transpose(-1, -2) / (32**0.5)
        return pred._replace(logits=pred.logits + residual), path

    def forward(self, x: Signals) -> Prediction:
        return self.forecast(x)[0]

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
        pred, path = self.forecast(x)
        value = loss(pred, v, rpm, motor, train_shift)
        if not self.supervise:
            return value
        if (
            target is None
            or target.shape != path.shape
            or target.requires_grad
            or not target.isfinite().all()
        ):
            raise ValueError("Expected detached latent supervision")
        return value + 0.5 * F.smooth_l1_loss(path, target, beta=0.2)


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    torch.set_num_threads(2)
    net, _ = load_inputs(root)
    streams, audit = collect(root)
    groups = []
    targets = []
    for key in ("train", "extra"):
        w = streams[key].data
        groups.append((encode(w, net), w))
        targets.append(future_targets(w.series, net))
    dev = streams["dev"].data
    validation = (encode(dev, net), dev)
    save(out, "training", dict(sources=audit, windows=[len(x.now) for x, _ in groups]))
    models = {}
    for arm in ("control", "rollout"):
        builder = partial(Rollout, supervise=arm == "rollout")
        model = fit("rotor", groups, validation, label=arm, build=builder, targets=targets)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        models[arm] = dict(
            hash=fingerprint(model),
            sha=digest(path),
            parameters=sum(t.numel() for t in model.parameters()),
        )
    if fingerprint(net) != LATENT or digest(SPEC) != policy:
        raise ValueError("Changed encoder or protocol")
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
