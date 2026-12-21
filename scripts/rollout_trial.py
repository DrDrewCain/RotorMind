"""Compare supervised latent rollouts with matched and historical flight models."""

from __future__ import annotations
import argparse
from pathlib import Path
import torch

from .body_attitude import pooled_forecast, report_scores
from .flight_rollout import Rollout, SPEC, future_targets
from .flight_dynamics import Dynamics
from .inertial_stream import Stream
from .instrument_motion import Forecast, encode
from .update_trial import Forecasts, checked_forecasts, compare_previous, locked_trial


@torch.no_grad()
def alignment(group: Stream, net: Dynamics, models: dict[str, Rollout]) -> dict:
    """Measure forecast error after issuing decisions. Never select models on these values."""
    x = encode(group.data, net)
    target = future_targets(group.data.series, net)
    states = {"persistence": x.latent[:, None]}
    for name, model in models.items():
        states[name] = model.forecast(x)[1]
    return {k: (z - target).square().mean((0, 2)).sqrt().tolist() for k, z in states.items()}


def evaluate(
    g: Stream,
    net: Dynamics,
    rotor: Forecast,
    models: dict[str, Rollout],
    key: str,
    out: Path,
    prior: Path,
) -> dict:
    @torch.no_grad()
    def predict(stream: Stream) -> Forecasts:
        x = encode(stream.data, net)
        return {
            arm: pooled_forecast(stream, x, model)
            for arm, model in {"rotor": rotor, **models}.items()
        }

    before, predictions = checked_forecasts(g, predict)
    scores, rows = report_scores(g, predictions, key, out, before)
    compare_previous(scores, rows, key, prior, "rollout")
    scores["latentRMSE"] = alignment(g, net, models)
    return scores


def run(root: Path, training: Path, rotor: Path, prior: Path, out: Path) -> None:
    locked_trial(
        root,
        training,
        rotor,
        prior,
        out,
        spec=SPEC,
        candidate="rollout",
        build=lambda arm: Rollout(supervise=arm == "rollout"),
        score=evaluate,
        metadata=dict(independent=None, retrospective=True),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "prior", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.training, args.rotor, args.prior, args.out)
