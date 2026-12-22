"""Compare two adaptive learners chronologically on the same unseen flight windows."""

from __future__ import annotations

import argparse
from itertools import groupby
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from typing import Iterable, Iterator

import torch

from . import flight_history
from .live_motion import Learner, replay
from .recorded_eval import TEST, load_predictor
from .train_flight import ACTIONS, directions


def summarize(events: list[tuple[dict, dict, bool]]) -> dict:
    if not events:
        raise ValueError("No eligible flight steps")

    def score(rows: list[tuple[dict, dict, bool]]) -> dict:
        pairs = [(a["predicted"] == a["actual"], b["predicted"] == b["actual"]) for a, b, _ in rows]
        return dict(
            count=len(rows),
            frozen=sum(a["baseline"] == a["actual"] for a, _, _ in rows),
            previous=sum(x for x, y in pairs),
            current=sum(y for x, y in pairs),
            helped=sum(y and not x for x, y in pairs),
            hurt=sum(x and not y for x, y in pairs),
        )

    outcomes = {name: score([e for e in events if e[0]["actual"] == name]) for name in ACTIONS}
    return dict(
        **score(events),
        directions=outcomes,
        changed=score([e for e in events if e[2]]),
        macroRecall={
            k: mean(r[k] / r["count"] for r in outcomes.values() if r["count"])
            for k in ("previous", "current", "frozen")
        },
        meanMetres=dict(
            previous=mean(a["metres"] for a, _, _ in events), current=mean(b["metres"] for _, b, _ in events)
        ),
        flights={name: score(list(rows)) for name, rows in groupby(events, lambda e: e[0]["source"])},
    )


def paired(
    learners: tuple[Learner, Learner], rows: Iterable[dict], profile: str
) -> Iterator[tuple[dict, dict, bool]]:
    previous = ""
    for row in rows:
        a, b = (net.ingest(row, profile) for net in learners)
        if any(net.rejected or net.gaps for net in learners):
            raise ValueError("Invalid or discontinuous replay")
        if a is not None and b is not None:
            if (a["actual"], a["baseline"]) != (b["actual"], b["baseline"]):
                raise ValueError("Forecasts are not paired")
            yield a, b, previous != a["actual"]
        elif a is not b:
            raise ValueError("Missing forecast")
        previous = ACTIONS[int(directions(torch.tensor([row["values"][3:6]])).item())]


def recorded_controls(nets: torch.nn.ModuleList, patch: flight_history.Temporal, rows: list[dict]) -> dict:
    """Separate the update radius and calibration from the temporal residual."""
    zero = {"recorded": 0.0}
    limited = Learner(nets, replace(patch, gains=zero, vertical=zero))
    calibrated = Learner(nets, replace(patch, gains=zero))
    result = summarize(list(paired((limited, calibrated), rows, "recorded")))
    return dict(limited=result["previous"], withCalibration=result["current"], count=result["count"])


def evaluate(base: Path, checkpoint: Path, recordings: Path, simulation: Path) -> dict:
    torch.set_num_threads(1)
    nets, meta = load_predictor(base)
    patch = flight_history.load(checkpoint, meta)
    learners = (Learner(nets), Learner(nets, patch))
    seen = set(patch.sources)
    with simulation.open() as f:
        episodes = sum(json.loads(line)["t"] == 0 for line in f)
    if not episodes:
        raise ValueError("No simulation episodes")
    print(json.dumps(dict(epoch=0, train=0, validation=episodes + len(TEST))), flush=True)
    recorded = list(replay(recordings, meta, patch.recordings))
    controls = recorded_controls(nets, patch, recorded)
    real = summarize(list(paired(learners, recorded, "recorded")))
    logs: list[tuple[dict, dict, bool]] = []
    for i, (source, seq) in enumerate(flight_history.episodes(simulation, seen), 1):
        rows = (dict(t=j, source=source, values=values) for j, values in enumerate(seq.tolist()))
        logs.extend(paired(learners, rows, "simulated"))
        print(
            json.dumps(
                dict(
                    epoch=i,
                    epochs=episodes,
                    recorded=real["current"] / real["count"],
                    simulated=sum(b["predicted"] == b["actual"] for _, b, _ in logs) / len(logs),
                )
            ),
            flush=True,
        )
    return dict(
        base=meta["sha256"],
        gains=patch.gains,
        vertical=patch.vertical,
        controls=controls,
        recorded=real,
        simulated=summarize(logs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "recordings", "simulation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args.base, args.checkpoint, args.recordings, args.simulation)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
