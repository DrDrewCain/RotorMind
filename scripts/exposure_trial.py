"""Compare maneuver-balanced sampling with matched and historical flight models."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
import torch

from .body_attitude import pooled_forecast, report_scores
from .flight_exposure import SPEC, strata
from .px4_instruments import keys
from .recorded_words import digest
from .flight_dynamics import Dynamics
from .inertial_stream import Stream
from .instrument_motion import Forecast, encode
from .update_trial import Forecasts, checked_forecasts, compare_previous, locked_trial


def evaluate(
    g: Stream,
    net: Dynamics,
    rotor: Forecast,
    models: dict[str, Forecast],
    key: str,
    out: Path,
    prior: Path,
    *,
    training_keys: set[bytes],
) -> dict:
    if training_keys.intersection(keys(g.data)):
        raise ValueError("Evaluation overlaps PX4 training")

    @torch.no_grad()
    def predict(stream: Stream) -> Forecasts:
        x = encode(stream.data, net)
        return {
            arm: pooled_forecast(stream, x, model)
            for arm, model in {"rotor": rotor, **models}.items()
        }

    before, predictions = checked_forecasts(g, predict)
    scores, rows = report_scores(g, predictions, key, out, before)
    compare_previous(scores, rows, key, prior, "focused")
    scores["overlap"] = 0
    for name, ids in zip(("lateFast", "lateClimb"), strata(g.data.series), strict=True):
        scores[name] = dict(
            n=len(ids),
            correct={
                arm: sum(trace[i]["actual"] == trace[i]["adaptive"] for i in ids.tolist())
                for arm, trace in rows.items()
            },
        )
    return scores


def verify_keys(training: Path) -> set[bytes]:
    meta = json.loads((training / "training.json").read_bytes())
    path = training / "training.keys"
    if digest(path) != meta["keys"]:
        raise ValueError("Training traces changed")
    raw = path.read_bytes()
    fingerprints = {raw[i : i + 32] for i in range(0, len(raw), 32)}
    expected = sum(r.get("distinct", 0) for r in meta["px4"]["records"].values())
    if not expected or len(raw) != 32 * expected or len(fingerprints) != expected:
        raise ValueError("Missing training traces")
    return fingerprints


def run(root: Path, training: Path, rotor: Path, prior: Path, out: Path) -> None:
    locked_trial(
        root,
        training,
        rotor,
        prior,
        out,
        spec=SPEC,
        candidate="focused",
        build=lambda _: Forecast("rotor"),
        score=partial(evaluate, training_keys=verify_keys(training)),
        metadata=dict(independent=None, retrospective=True),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "prior", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.training, args.rotor, args.prior, args.out)
