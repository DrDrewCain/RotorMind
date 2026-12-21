"""Manual flight transfer on physical UTIAS recordings. Local research only.

Goudar, Zhao & Schoellig, Range-Visual-Inertial Sensor Fusion for Micro Aerial
Vehicle Localization and Navigation. IEEE RA-L 2024, doi:10.1109/LRA.2023.3335772
https://learnsyslab.github.io/utias_ra_loc/ . Use Vicon ground truth only.
Header times are measurement time. No radio, VIO, arrival latency or routes.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from .climb_transfer import assess
from .dronepropa import check_overlap, corpus
from .flight_jepa import load_shadow
from .flight_recall import HZ, report
from .freestyle_replay import CHECKPOINT
from .marker_flight import ENCODER, HEADS, confidence
from .recall_logs import held, training
from .recorded_words import digest
from .temporal_flight import decisions, features, join, matrix, train
from .world_adapter import fingerprint

RELEASES = {
    "data.zip": ("manual", 16, "76dc100b537593aece8faed6667d5383881cb6f703742af4411cc442cc3e9b79"),
    "vicon2.zip": ("planned", 4, "cc463a5a521c39bda9796d7094cbe32a662147d731e0c9178221b525a6c872f9"),
}


def sample(stamps: np.ndarray, xyz: np.ndarray) -> tuple[list[Tensor], dict]:
    if (
        stamps.ndim != 1
        or stamps.dtype != np.int64
        or not len(stamps)
        or stamps.min() < 0
        or xyz.shape != (len(stamps), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid Vicon stream")
    # Keep the first sample and then only new records, without sorting late packets.
    keep = np.r_[True, stamps[1:] > np.maximum.accumulate(stamps[:-1])]
    times = stamps[keep]
    points = xyz[keep][:, [0, 2, 1]] * [1.0, 1.0, -1.0]
    breaks = np.flatnonzero(np.diff(times) > 100_000_000) + 1
    tracks = []
    omitted = 0
    for ids in np.split(np.arange(len(times)), breaks):
        t = times[ids] - times[ids[0]]
        if t[-1] < 2_150_000_000:
            omitted += len(t)
            continue
        ticks = np.arange(0, t[-1] + 1, 1_000_000_000 // HZ)
        idx = np.searchsorted(t, ticks, side="right") - 1
        if (t[idx] > ticks).any():
            raise ValueError("Noncausal reference")
        p = torch.from_numpy(points[ids[idx]])
        tracks.append(torch.cat([p[3:], (p[3:] - p[:-3]) / 0.15], 1).float())
    return tracks, dict(samples=len(stamps), late=int((~keep).sum()), gaps=len(breaks),
                        too_short=omitted, segments=len(tracks))


def split(folder: Path) -> tuple[dict[str, dict[str, Tensor]], dict]:
    sets: dict[str, dict[str, Tensor]] = {"training": {}, "manual": {}, "planned": {}}
    meta = {}
    unique = set()
    seen: list[Tensor] = []
    for path, (name, count, signature) in RELEASES.items():
        if digest(folder / path) != signature:
            raise ValueError("Changed UTIAS archive")
        with ZipFile(folder / path) as z:
            for trial in range(1, count + 1):
                key = f"{name}-{trial:02d}"
                part = "training" if name == "manual" and trial <= 8 else name
                data = z.read(f"trial{trial}/ground_truth.csv")
                identifier = sha256(data).hexdigest()
                if identifier in unique:
                    raise ValueError("Duplicated ground truth")
                unique.add(identifier)
                t = np.loadtxt(BytesIO(data), delimiter=",", skiprows=1, usecols=2, dtype=np.int64)
                xyz = np.loadtxt(BytesIO(data), delimiter=",", skiprows=1, usecols=(4, 5, 6))
                tracks, info = sample(t, xyz)
                if not tracks:
                    raise ValueError("Missing Vicon trial")
                check_overlap(seen, tracks)
                seen.extend(tracks)
                meta[key] = dict(**info, sha256=identifier, partition=part)
                for i, track in enumerate(tracks):
                    sets[part][f"{key}/{i}"] = track
    return sets, meta


def run(root: Path, out: Path) -> None:
    import xgboost as xgb

    torch.set_num_threads(1)
    parent = root / "centered-run-183/motion.pt"
    old = root / "tempo-02/long.ubj"
    if digest(parent) != CHECKPOINT or digest(old) != HEADS["long"]:
        raise ValueError("Unexpected control")
    known = torch.load(parent, map_location="cpu", weights_only=True)["hashes"]
    model = load_shadow(parent, root / "euroc")
    raw = torch.load(root / "climb-01/models.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(raw["candidate"])
    model.eval()
    if fingerprint(model) != ENCODER:
        raise ValueError("Changed JEPA")
    banks, dev = training(root, known)
    sets, meta = held(root, known)
    healthy, test, manifest = corpus(root / "external/dronepropa")
    banks.append(list(healthy.values()))
    sets["dronepropa"] = test
    new, sources = split(root / "external/utias")
    reference = [b for g in banks for b in g] + dev + [b for g2 in sets.values() for b in g2.values()]
    check_overlap(reference, [b for bank in new.values() for b in bank.values()])
    banks.append(list(new.pop("training").values()))
    sets.update(new)
    out.mkdir(exist_ok=False)
    candidate = out / "manual.ubj"
    groups = [join([features(model, b, 1) for b in group]) for group in banks]
    valid = join([features(model, b, HZ) for b in dev])
    train(groups, valid, True, candidate)
    heads = []
    for file in (old, candidate):
        head = xgb.Booster(params={"nthread": 1})
        head.load_model(file)
        head.set_param("nthread", "1")
        heads.append(head)
    scores = {}
    fresh: list[dict] = []
    for name, data in sets.items():
        events: list[dict] = []
        for key, track in data.items():
            batch = features(model, track, HZ)
            values = matrix(batch, True)
            logits = [torch.from_numpy(h.inplace_predict(values, predict_type="margin")) for h in heads]
            rows = decisions(key, logits, batch)
            if rows != decisions(key, logits, batch):
                raise ValueError("Inconsistent online replay")
            events.extend(rows)
        if name in new:
            fresh.extend(events)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
        scores[name] = dict(**assess(events), interval=confidence(events))
        a = scores[name]["adaptive"]
        report(dataset=name, n=len(events), accuracy=a["accuracy"], changed=a["changed"],
               climb=[a["climbsCorrect"], a["climbs"]])
    if scores["euroc"]["adaptive"]["n"] != 448 or fingerprint(model) != ENCODER:
        raise ValueError("Changed validation or model")
    pooled = assess(fresh)
    passed = (len({e["file"].split("/")[0] for e in fresh}) == 12 and pooled["enough_support"]
              and all(scores[k]["metrics_passed"] for k in ("manual", "planned", "euroc")))
    (out / "sources.json").write_text(json.dumps(dict(utias=sources, earlier=meta, healthy=manifest)))
    result = dict(scores=scores, new_trials=pooled, model=digest(candidate), control=digest(old),
                  encoder=ENCODER, passed=passed, deployed=False, repeat_identical=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
