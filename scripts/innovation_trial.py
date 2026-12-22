"""Evaluate quarter-second online learning on unchanged one-second flight anchors."""

from __future__ import annotations
import argparse
from pathlib import Path

import torch

from .body_attitude import pooled_forecast, report_scores
from .flight_dynamics import Dynamics
from .flight_innovation import SPEC, Filter, dense, features, replay
from .flight_update import FEATURES, segments
from .inertial_stream import Stream
from .instrument_motion import Forecast, encode
from .transition_time import correct
from .update_trial import Forecasts, checked_forecasts, compare_previous, locked_trial


def evaluate(
    g: Stream,
    net: Dynamics,
    rotor: Forecast,
    models: dict[str, Filter],
    key: str,
    out: Path,
    prior: Path,
) -> dict:
    @torch.no_grad()
    def predict(stream: Stream) -> Forecasts:
        original = encode(stream.data, net)
        forecasts = {"rotor": pooled_forecast(stream, original, rotor)}
        windows, anchors, ranges = dense(stream)
        x = features(windows, net)
        if not torch.equal(x.signals.now[anchors], original.now):
            raise ValueError("Displaced decision")
        for arm, model in models.items():
            heads, online = replay(model, x, ranges)
            raw = heads[anchors]
            gradient = correct(raw[:, -1].log_softmax(1), original.now, stream.flights)
            forecasts[arm] = raw.argmax(2), gradient.argmax(1), online[anchors].argmax(1)
        return forecasts

    before, predictions = checked_forecasts(g, predict)
    scores, rows = report_scores(g, predictions, key, out, before)
    compare_previous(scores, rows, key, prior, "innovation")
    lengths = [4 * (b - a - 1) + 1 for a, b in segments(g.flights)]
    scores["ticks"] = sum(lengths)
    scores["corrections"] = sum(max(0, n - 4) for n in lengths)
    for arm in models:
        scores[arm]["updates"] = scores["corrections"]
    return scores


def run(root: Path, training: Path, rotor: Path, prior: Path, out: Path) -> None:
    locked_trial(
        root,
        training,
        rotor,
        prior,
        out,
        spec=SPEC,
        candidate="innovation",
        build=lambda arm: Filter(arm == "innovation"),
        score=evaluate,
        metadata=dict(
            independent=None, retrospective=True, fastWeights=FEATURES, tickHz=4, scoreHz=1
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "prior", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.training, args.rotor, args.prior, args.out)
