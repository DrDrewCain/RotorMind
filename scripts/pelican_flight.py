"""Route-free indoor transfer experiment using the AscTec Pelican dataset.

University of Waterloo WAVELab, https://github.com/wavelab/pelican_dataset
N. Mohajerin, M. Mozifian and S. L. Waslander, Deep Learning a Quadrotor
Dynamic Model for Multi-Step Prediction (ICRA 2018). N. Mohajerin and
S. L. Waslander, Multistep Prediction of Dynamic Systems With Recurrent
Neural Networks (TNNLS 2019). Use the authors' original MAT file.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .climb_transfer import assess
from .dronepropa import check_overlap, corpus as propellers
from .flight_jepa import MotionJEPA, load_shadow
from .flight_recall import HZ, report
from .freestyle_replay import CHECKPOINT
from .marker_flight import ENCODER, MEMBERS, confidence, read_capture
from .recall_logs import from_positions, held, training
from .recorded_words import digest
from .temporal_flight import Batch, decisions, features, join, matrix, train
from .train_flight import directions
from .utias_flight import split
from .world_adapter import fingerprint

RELEASE = "05fa065148c21cac86d07996c1479d349578f84fd9863c726466349579e3d1fb"
CONTROL = "a94105d2356ab9fa6ab32fe4379e7d19f66207394ac41fcc2766e893e3866f61"
Tracks = dict[str, Tensor]


def position(row: dict) -> Tensor:
    """Pos is already in metres in the released file. Vel checks units only."""
    n = row["len"]
    p, v = row["Pos"], row["Vel"]
    if (
        n < 225
        or p.shape != (n, 3)
        or v.shape != (n - 1, 3)
        or not np.isfinite(p).all()
        or np.max(np.abs(p)) > 6
        or not np.allclose(np.diff(p, axis=0) * 100, v, atol=1e-7, rtol=0)
    ):
        raise ValueError("Invalid Vicon geometry, sampling or units")
    xyz = p[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    return from_positions(xyz, np.arange(n) / 100, 5, 15)


def corpus(path: Path) -> tuple[Tracks, Tracks, dict]:
    if path.stat().st_size != 238139846 or digest(path) != RELEASE:
        raise ValueError("Unknown Pelican release")
    from scipy.io import loadmat

    flights = loadmat(path, variable_names=["flights"], simplify_cells=True)["flights"]
    if len(flights) != 54 or sum(row["len"] for row in flights) != 1388410:
        raise ValueError("Incomplete Pelican collection")
    learn: Tracks = {}
    test: Tracks = {}
    hashes = {}
    for i, row in enumerate(flights, 1):
        key = f"pelican-{i:02d}"
        track = position(row)
        hashes[key] = sha256(row["Pos"].tobytes()).hexdigest()
        (learn if i <= 36 else test)[key] = track
    if len(set(hashes.values())) != len(flights):
        raise ValueError("Repeated flight")
    check_overlap(list(learn.values()), list(test.values()))
    return learn, test, hashes


@torch.no_grad()
def samples(model: MotionJEPA, track: Tensor, stride: int) -> Batch:
    """Measure through t-50ms, forecast t+1s. Allow all five smoothing taps."""
    if stride not in (4, HZ):
        raise ValueError("Unexpected cadence")
    a, b, now, _, jepa = features(model, track[:-1], 1 if stride == 4 else HZ)
    step = 4 if stride == 4 else 1
    actual = directions(track[2 * HZ + 1 :: stride, 3:])
    return a[::step], b[::step], now[::step], actual, jepa[::step]


def qualify(original: dict, independent: dict, keys: list[str]) -> bool:
    return bool(
        original["adaptive"]["n"] == 448
        and original["metrics_passed"]
        and independent["metrics_passed"]
        and independent["enough_support"]
        and sorted(keys) == [f"pelican-{i:02d}" for i in range(37, 55)]
    )


def load_sets(root: Path, known: dict[str, str]) -> tuple[list[list[Tensor]], list[Tensor], dict[str, Tracks], dict]:
    banks, dev = training(root, known)
    tests, sources = held(root, known)
    local = root / "external"
    healthy, tests["dronepropa"], sources["dronepropa"] = propellers(local / "dronepropa")
    banks.append(list(healthy.values()))
    toronto, sources["utias"] = split(local / "utias")
    banks.append(list(toronto.pop("training").values()))
    tests.update(toronto)
    markers: Tracks = {}
    sources["markers"] = {}
    for file in list(MEMBERS)[:7]:
        tracks, sources["markers"][file] = read_capture(local / "hml/public/extracted", file)
        markers.update(tracks)
    tests["markers"] = markers
    extra, tests["pelican"], sources["pelican"] = corpus(local / "pelican/flights.mat")
    banks.append(list(extra.values()))
    check_overlap([t for b in banks for t in b], dev + [t for b in tests.values() for t in b.values()])
    return banks, dev, tests, sources


@torch.no_grad()
def run(root: Path, out: Path) -> None:
    import xgboost as xgb

    torch.set_num_threads(1)
    parent = root / "centered-run-183/motion.pt"
    old = root / "utias-01/manual.ubj"
    if digest(parent) != CHECKPOINT or digest(old) != CONTROL:
        raise ValueError("Unexpected reference model")
    known = torch.load(parent, map_location="cpu", weights_only=True)["hashes"]
    model = load_shadow(parent, root / "euroc")
    raw = torch.load(root / "climb-01/models.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(raw["candidate"])
    model.eval()
    if fingerprint(model) != ENCODER:
        raise ValueError("Changed JEPA")
    banks, dev, tests, sources = load_sets(root, known)
    out.mkdir(exist_ok=False)
    (out / "sources.json").write_text(json.dumps(sources))
    groups = [join([features(model, b, 1) for b in g]) for g in banks[:-1]]
    groups.append(join([samples(model, b, 4) for b in banks[-1]]))
    transitions = [torch.bincount(7 * g[2] + g[3], minlength=49).view(7, 7).tolist() for g in groups]
    valid = join([features(model, b, HZ) for b in dev])
    path = out / "pelican.ubj"
    train(groups, valid, True, path)
    heads = []
    for file in (old, path):
        head = xgb.Booster(params={"nthread": 1})
        head.load_model(file)
        head.set_param("nthread", "1")
        heads.append(head)
    scores: dict[str, dict] = {}
    for name, data in tests.items():
        lag = 2 if name == "pelican" else 1
        events: list[dict] = []
        for key, b in data.items():
            batch = samples(model, b, HZ) if name == "pelican" else features(model, b, HZ)
            values = matrix(batch, True)
            logits = [torch.from_numpy(h.inplace_predict(values, predict_type="margin")) for h in heads]
            rows = decisions(key, logits, batch, lag=lag)
            if rows != decisions(key, logits, batch, lag=lag):
                raise ValueError("Non-reproducible delayed replay")
            events.extend(rows)
        if name == "euroc":
            reference = [json.loads(line) for line in (root / "utias-01/euroc.jsonl").read_bytes().splitlines()]
            if len(events) != 448 or any(
                any(a[k] != b0[k] for k in ("t", "file", "now", "actual", "jepa"))
                or a["control"] != b0["fixed"] or a["control_online"] != b0["adaptive"]
                for a, b0 in zip(events, reference, strict=True)
            ):
                raise ValueError("Original benchmark or baseline changed")
        (out / f"{name}.jsonl").write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
        scores[name] = dict(**assess(events), interval=confidence(events), lag=lag)
        a = scores[name]["adaptive"]
        report(dataset=name, n=a["n"], accuracy=a["accuracy"], changed=a["changed"],
               climb=[a["climbsCorrect"], a["climbs"]])
    if fingerprint(model) != ENCODER:
        raise ValueError("Frozen encoder changed")
    result = dict(
        encoder=ENCODER, model=digest(path), control=CONTROL, release=RELEASE,
        training_transitions=transitions, scores=scores, repeat_identical=True, deployed=False,
        passed=qualify(scores["euroc"], scores["pelican"], list(tests["pelican"])),
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
