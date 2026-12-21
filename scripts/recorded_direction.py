"""Compare one-second JEPA, persistence and a fixed-share router on intact flight logs.

euROBIN Nancy (Suarez et al., CC BY 4.0), doi:10.5281/zenodo.14978353.
GrapeSLAM (Wang et al., CC BY 4.0), doi:10.5281/zenodo.14658376.
Both are converted to east, up, south. No orders, control or future signals.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from . import field_replay
from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import MotionJEPA, load_shadow
from .online_direction import forecast
from .recorded_eval import TEST
from .recorded_words import digest

NANCY = "35a3493e8d4b10af40b6c1c3ab17b8a462439a9e31576b53e5500de42cc6497b"


def intervals(outputs: np.ndarray) -> Iterator[tuple[float, float]]:
    """Use the authors' >1100 PWM segmentation and 10 second minimum."""
    if outputs.ndim != 2 or outputs.shape[1] < 3 or not np.isfinite(outputs[:, 1:3]).all():
        raise ValueError("Invalid motor stream")
    active = outputs[:, 2] > 1100
    stamps = outputs[:, 1]
    if (np.diff(stamps) <= 0).any():
        raise ValueError("Non-monotonic motor stream")
    start = None
    for i, state in enumerate(active):
        if state and start is None:
            start = stamps[i]
        if start is not None and (not state or i == len(active) - 1):
            if stamps[i] - start >= 10e6:
                yield start, stamps[i]
            start = None


def timing(values: np.ndarray) -> Iterator[Tensor]:
    """Pair ten 10-Hz ticks per second, splitting at dropped or delayed readings."""
    if values.ndim != 2 or values.shape[1] < 13:
        raise ValueError("Missing NED state columns")
    data = values[:, [1, 11, 12, 10, 7, 8, 6]]
    if not np.isfinite(data).all() or (np.diff(data[:, 0]) <= 0).any():
        raise ValueError("Invalid telemetry clock or values")
    breaks = np.flatnonzero(np.abs(np.diff(data[:, 0]) - 1e5) > 30000) + 1
    for block in np.split(data, breaks):
        if len(block) < 21:
            continue
        t = np.arange(0, len(block), 10)
        if (np.abs(np.diff(block[t, 0]) - 1e6) > 30000).any():
            raise ValueError("Forecast interval outside one second ± 30 ms")
        transformed = block[:, 1:] * np.array([1, -1, -1, 1, -1, -1])
        samples = np.c_[transformed[t], transformed[np.maximum(t - 2, 0), 3:]]
        yield torch.tensor(samples, dtype=torch.float32)


def nancy(archive: Path) -> Iterator[tuple[str, list[Tensor]]]:
    from scipy.io import loadmat

    if digest(archive) != NANCY:
        raise ValueError("Unexpected Nancy archive")
    with ZipFile(archive) as data:
        files = sorted(n for n in data.namelist() if n.endswith(".mat"))
        if len(files) != 42:
            raise ValueError("Missing flight logs")
        for name in files:
            m = loadmat(
                io.BytesIO(data.read(name)),
                variable_names=["XKF1_label", "XKF1_1", "RCOU"],
                squeeze_me=True,
            )
            if list(m["XKF1_label"][[1, 6, 7, 8, 10, 11, 12]]) != [
                "TimeUS",
                "VN",
                "VE",
                "VD",
                "PN",
                "PE",
                "PD",
            ]:
                raise ValueError("Unrecognized state schema")
            k = m["XKF1_1"]
            parts: list[Tensor] = []
            for start, stop in intervals(m["RCOU"]):
                parts.extend(timing(k[(k[:, 1] >= start) & (k[:, 1] <= stop)]))
            yield Path(name).stem, parts


def score(events: list[dict], key: str) -> dict:
    def col(k: str) -> Tensor:
        return torch.tensor([e[k] for e in events])

    return summary(col("actual"), col("persistence"), col(key))


def evaluate(euroc: Path, checkpoint: Path, source: str, records: Path, out: Path) -> dict:
    torch.set_num_threads(1)
    model = load_shadow(checkpoint, euroc)
    streams: Iterator[tuple[str, list[Tensor]]]
    if source == "nancy":
        streams = nancy(records)
        total = 42
    elif source == "grape":
        streams = (
            (p.stem, list(field_replay.segments(field_replay.measurements(p))))
            for p in field_replay.verify(records)
        )
        total = 24
    elif source == "swarm":
        from .swarm_replay import archives, flights

        tracks = list(flights(archives(records)))
        streams = iter(tracks)
        total = len(tracks)
    elif source == "euroc":
        streams = ((key, [seq]) for key, seq in zip(TEST, recorded(euroc, TEST, 200), strict=True))
        total = len(TEST)
    else:
        raise ValueError("Unknown flight source")
    return evaluate_streams(model, checkpoint, source, streams, total, out)


def evaluate_streams(
    model: MotionJEPA,
    checkpoint: Path,
    source: str,
    streams: Iterator[tuple[str, list[Tensor]]],
    total: int,
    out: Path,
) -> dict:
    out.mkdir(exist_ok=False)
    print(json.dumps(dict(epoch=0, train=0, validation=total)), flush=True)
    events: list[dict] = []
    details = []
    with (out / "events.jsonl").open("x") as log:
        for i, (name, tracks) in enumerate(streams, 1):
            first = len(events)
            for part, rows in enumerate(tracks):
                for event in forecast(rows, model):
                    log.write(
                        json.dumps(dict(source=name, part=part, **event), allow_nan=False) + "\n"
                    )
                    events.append(event)
            log.flush()
            details.append(dict(log=name, segments=len(tracks), n=len(events) - first))
            if events:
                info = score(events, "predicted")
                print(
                    json.dumps(
                        dict(
                            epoch=i,
                            epochs=total,
                            one_second=info["accuracy"],
                            macro=info["macroRecall"],
                        )
                    ),
                    flush=True,
                )
    if not events or len(details) != total:
        raise ValueError("Missing trajectories")
    results = {k: score(events, k) for k in ("predicted", "jepa", "persistence")}
    report = dict(
        domain=source,
        checkpoint=digest(checkpoint),
        files=details,
        scores=results,
        threshold=0.90,
        horizon_seconds=1,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("euroc", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", choices=["euroc", "nancy", "grape", "swarm"])
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.euroc, args.checkpoint, args.source, args.records, args.out)
