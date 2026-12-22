"""Route-free readout transfer on CMU DJI Matrice 100 logs, Rodrigues et al.

Data: doi:10.1184/R1/12683453, CC BY 4.0, parameters.csv and flights.zip.
No planned flight information or raw coordinates enter the scoring model.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import MotionJEPA, load_shadow, observation
from .freestyle_replay import CHECKPOINT
from .multirate_flight import Samples, evaluate, fit
from .pilot_transfer import relative, unseen
from .recorded_eval import EUROC, TRAIN, TEST, VALIDATION
from .recorded_words import digest
from .train_flight import directions

ARCHIVE = "98f65a1ab54a8b618c169fdf49311a53ff1fefed86fdc3f440d6a0166ce49fb1"
PARAMETERS = "568dffaed11a4d335ef4f8a932b342c836907af2f4aa54da9b4a0e2ffef2108a"


def split(date: str, route: str) -> str:
    if route in ("A1", "A2", "A3"):
        return "ground"
    if route not in ("H", "R1", "R2", "R3", "R4", "R5", "R6", "R7"):
        raise ValueError("Unknown route")
    if "2019-06-05" <= date <= "2019-07-15" or date == "2019-07-24":
        if route != "R1":
            raise ValueError("Expected R1 only for training and development")
        return "dev" if date == "2019-07-24" else "train"
    return "hover" if route == "H" else "repeat" if route == "R1" else "novel"


def segments(data: np.ndarray) -> Iterator[tuple[Tensor, Tensor]]:
    """Use the latest available fix at each scheduled tick. Preserve the actual intervals."""
    if (
        data.ndim != 2
        or data.shape[1] != 4
        or len(data) < 2
        or not np.isfinite(data).all()
        or (np.diff(data[:, 0]) <= 0).any()
        or np.abs(data[:, 1]).max() > 180
        or np.abs(data[:, 2]).max() > 90
    ):
        raise ValueError("Expected ordered time, longitude, latitude, altitude")
    for block in np.split(data, np.flatnonzero(np.diff(data[:, 0]) > 0.5) + 1):
        t = block[:, 0] - block[0, 0]
        if t[-1] < 2.9:
            continue
        scale = np.array([np.cos(np.deg2rad(block[0, 2])) * 111195.0, 1.0, -111195.0])
        pos = (block[:, [1, 3, 2]] - block[0, [1, 3, 2]]) * scale
        grid = np.arange(0.9, t[-1] + 1e-8, 1.0)
        # Search irregular fixes directly. Long gaps already split the stream.
        i = np.searchsorted(t, grid + 1e-9, side="right") - 1
        j = np.searchsorted(t, grid - 0.3 + 1e-9, side="right") - 1
        k = np.searchsorted(t, grid - 0.6 + 1e-9, side="right") - 1

        def speed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            # A slow sensor may return the same fix for two grid points.
            prior = np.minimum(a - 1, b)
            if (prior < 0).any():
                raise ValueError("Missing past fixes")
            return np.asarray((pos[a] - pos[prior]) / (t[a] - t[prior])[:, None])

        values = np.c_[pos[i], speed(i, j), speed(j, k)]
        yield torch.tensor(values, dtype=torch.float32), torch.from_numpy(np.diff(t[i])[1:])


def history(rows: Tensor) -> Tensor:
    """Summaries of completed movement only. Missing past values repeat the first observation."""
    t = torch.arange(1, len(rows) - 1)
    pos = rows[:, :3]
    v = rows[:, 3:6]
    actions = directions(v)
    past = (t[:, None] - torch.arange(33)).clamp_min(0)
    previous = actions[past]
    run = (previous[:, 1:] == previous[:, 0:1]).float().cumprod(1).sum(1)
    transitions = (previous[:, 1:] != previous[:, :-1]).float().sum(1)
    stats = torch.stack((run, transitions), 1)[:, None].expand(-1, 7, -1)
    vectors = []
    for lag in (1, 2, 4, 8, 16, 32):
        start = past[:, lag]
        vectors.extend([v[start], (pos[t] - pos[start]) / (t - start)[:, None]])
    return torch.cat([relative(torch.stack(vectors, 1)), stats], 2)


@torch.no_grad()
def features(net: MotionJEPA, rows: Tensor, context: bool = False) -> Samples:
    x = observation(rows[:-2], rows[1:-1])
    output = net.forecast(x)[2]
    scores = output[:, :7]
    now = directions(x[:, 0])
    vectors = torch.cat([x, output[:, None, 7:], (x[:, 0] + 2 * x[:, 2])[:, None]], 1)
    aux = torch.stack([scores.log_softmax(1), F.one_hot(now, 7).float()], 2)
    z = torch.cat([relative(vectors), aux], 2)
    if context:
        z = torch.cat([history(rows), z], 2)
    return Samples(z, directions(rows[2:, 3:6]), now, scores.argmax(1))


def corpus(
    root: Path, net: MotionJEPA, known: set[str], context: bool = False
) -> tuple[dict[str, dict[str, Samples]], dict[str, Tensor], list[dict]]:
    params = root / "parameters.csv"
    source = root / "flights.zip"
    if digest(params) != PARAMETERS or digest(source) != ARCHIVE:
        raise ValueError("Unrecognized CMU release")
    with params.open(newline="") as f:
        rows = list(csv.DictReader(f))
    members = {"flights/" + str(int(r["flight"])) + ".csv" for r in rows}
    if len(members) != 209 or len(rows) != 209:
        raise ValueError("Repeated or missing flight")
    records: dict[str, dict[str, Samples]] = defaultdict(dict)
    delays = {}
    manifest = []
    days: dict[str, str] = {}
    seen = set(known)
    ground_tracks: set[str] = set()
    with ZipFile(source) as z:
        files = [n for n in z.namelist() if n.endswith(".csv")]
        if len(files) != len(members) or set(files) != members:
            raise ValueError("Missing recorded data")
        for r in rows:
            subset = split(r["date"], r["route"])
            side = subset if subset in ("train", "dev", "ground") else "test"
            if side != "ground" and days.setdefault(r["date"], side) != side:
                raise ValueError("Date in multiple partitions")
            key = str(int(r["flight"]))
            raw = z.read("flights/" + key + ".csv")
            if raw.splitlines()[0].decode().split(",")[5:8] != [
                "position_x",
                "position_y",
                "position_z",
            ] or not raw.startswith(b"time,"):
                raise ValueError("Unrecognized sensor columns")
            data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1, usecols=(0, 5, 6, 7))
            h = sha256(raw).hexdigest()
            track = sha256(data[:, 1:].tobytes()).hexdigest()
            duplicate_ground = side == "ground" and track in ground_tracks
            if h in seen or (track in seen and not duplicate_ground):
                raise ValueError("Repeated telemetry")
            seen.update([h, track])
            if side == "ground":
                ground_tracks.add(track)
            n = 0
            if side != "ground":
                for i, (samples, dt) in enumerate(segments(data)):
                    name = f"{key}-{i}"
                    records[subset][name] = features(net, samples, context)
                    delays[name] = dt
                    n += len(dt)
                if not n:
                    raise ValueError("No usable forecast in flight")
            manifest.append(
                dict(
                    flight=key,
                    day=r["date"],
                    split=subset,
                    n=n,
                    hash=h,
                    positions=track,
                    duplicate_ground=duplicate_ground,
                )
            )
    return records, delays, manifest


def breakdown(events: list[dict]) -> dict:
    def col(k: str) -> Tensor:
        return torch.tensor([row[k] for row in events])

    return {
        k: summary(col("actual"), col("now"), col(k)) for k in ("now", "jepa", "fixed", "adaptive")
    }


def run(root: Path, parent: Path, out: Path, extra: bool, context: bool = False) -> None:
    torch.set_num_threads(1)
    if digest(parent) != CHECKPOINT:
        raise ValueError("Unexpected JEPA parent")
    base = load_shadow(parent, root / "euroc")
    hashes = torch.load(parent, map_location="cpu", weights_only=True)["hashes"]
    for name in EUROC:
        if digest(root / "euroc" / (name + ".csv")) != hashes[name]:
            raise ValueError("Changed reference poses")
    held, _ = unseen(root / "external/uzh-tracks", set(hashes.values()))
    groups, delays, meta = corpus(root / "external/cmu", base, set(hashes.values()), context)
    out.mkdir(exist_ok=False)
    (out / "sources.json").write_text(json.dumps(meta, indent=2))
    train = [features(base, t, context) for t in recorded(root / "euroc", TRAIN, 10)]
    dev = [features(base, t, context) for t in recorded(root / "euroc", VALIDATION, 200)]
    if extra:
        train += list(groups["train"].values())
    selected = fit(train, dev, out, second_dev=list(groups["dev"].values()))
    euroc = {
        k: features(base, t, context)
        for k, t in zip(TEST, recorded(root / "euroc", TEST, 200), strict=True)
    }
    zurich = {k: features(base, t, context) for k, _, t in held}
    test = {k: v for group in ("novel", "repeat", "hover") for k, v in groups[group].items()}
    full = evaluate(out / "delivery.jsonl", test, sum(len(delays[k]) for k in test))
    events = [json.loads(row) for row in (out / "delivery.jsonl").read_text().splitlines()]
    strict = [e for e in events if abs(float(delays[e["file"]][e["t"]]) - 1.0) <= 0.03000001]
    report = dict(
        extra=extra,
        context=context,
        source=ARCHIVE,
        model=CHECKPOINT,
        selected=selected,
        deployed=False,
        flights=Counter(r["split"] for r in meta),
        delivery=full,
        within_30ms=breakdown(strict),
        subsets={
            k: breakdown([e for e in events if e["file"] in groups[k]])
            for k in ("novel", "repeat", "hover")
        },
        euroc=evaluate(out / "euroc.jsonl", euroc, 448),
        zurich=evaluate(out / "zurich.jsonl", zurich, 590),
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--context", action="store_true")
    args = p.parse_args()
    run(args.root, args.model, args.out, args.extra, args.context)
