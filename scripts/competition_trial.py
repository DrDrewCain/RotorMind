"""Compare directional rank supervision with matched and historical flight models."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from .body_attitude import pooled_forecast, report_scores
from .feedback_trial import paired
from .flight_competition import Competition, SPEC, mechanisms
from .flight_dynamics import Dynamics
from .inertial_stream import Stream
from .instrument_motion import Forecast, encode
from .recorded_words import digest
from .update_trial import Forecasts, checked_forecasts, counts, locked_trial, passes


def evaluate(
    g: Stream,
    net: Dynamics,
    rotor: Forecast,
    models: dict[str, Competition],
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
    previous = json.loads((prior / "results.json").read_bytes())["results"][key]
    if scores["rotor"]["trace"] != previous["rotor"]["trace"]:
        raise ValueError("Forecast clocks, baseline or outcomes changed")
    reference = prior / (key + "-learned.jsonl")
    if digest(reference) != previous["learned"]["trace"]:
        raise ValueError("Changed adaptive reference")
    original = list(map(json.loads, reference.read_bytes().splitlines()))
    candidate = rows["ranked"]
    scores["paired"] = {
        k: paired(src, candidate)
        for k, src in [
            ("rotor", rows["rotor"]),
            ("control", rows["control"]),
            ("previous", original),
        ]
    }
    support = counts(candidate) if key == "fleet" else None
    scores["support"] = support
    series = g.data.series
    scores["mechanisms"] = mechanisms(series[:, 20, :3], series[:, -1, :3])
    scores["passed"] = passes(
        dict(scores, learned=scores["ranked"]), support, original=key == "euroc"
    ) and all(
        scores["ranked"][mode]["correct"] >= previous["learned"][mode]["correct"]
        for mode in ("fixed", "adaptive")
    )
    return scores


def run(root: Path, training: Path, rotor: Path, prior: Path, out: Path) -> None:
    locked_trial(
        root,
        training,
        rotor,
        prior,
        out,
        spec=SPEC,
        candidate="ranked",
        build=lambda arm: Competition("rotor", 50, supervised=arm == "ranked"),
        score=evaluate,
        metadata=dict(independent=None, retrospective=True),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "prior", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.training, args.rotor, args.prior, args.out)
