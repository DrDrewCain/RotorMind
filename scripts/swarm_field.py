"""Replay the individual physical Crazyflie tracks from CATS-Lab/UAM-FD.

https://github.com/CATS-Lab/UAM-FD/tree/81c96301a2d1ff5a0d5b939cb7764507ee830afd
Use only the field_test_trajs subtree from this Git revision. The regular-clock
records have uncertain preprocessing and are also reported separately.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor

from .axis_flight import AxisForecast, OFFSETS
from .climb_transfer import assess
from .flight_recall import report
from .freestyle_replay import CHECKPOINT
from .marker_flight import confidence
from .pelican_flight import load_sets
from .px4_trial import audit
from .recorded_words import digest
from .stereo_flight import prior_model
from .temporal_flight import decisions
from .train_flight import directions
from .world_adapter import fingerprint

NS = 1_000_000_000
INVENTORY = "4b247464bc9477cd91e262bbdd1a0ffcd40e91a44323fb649fc0b96e466bbccd"
MODELS = {
    "natural": "645c167aedc70802bd23ea909f5a7c28123b1afe8cc30c87fb4892ecd43a7aff",
    "changes": "7b41f01882b3dcd928b1896dc19b83f1cd44444fc3b3efafa067c7506b623edd",
}


def read_positions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # Discard destination columns at the parser boundary. ID is checked and dropped.
    with path.open() as f:
        if f.readline().strip() != "id,time,px,py,pz,dest_px,dest_py,dest_pz":
            raise ValueError("Expected per-aircraft position records")
        rows = np.loadtxt(f, delimiter=",", usecols=(0, 1, 2, 4, 3), ndmin=2)
    if not np.isfinite(rows).all() or not (rows[:, 0] == int(path.stem.split("_cf")[-1])).all():
        raise ValueError("Invalid position or aircraft identity")
    return np.rint(rows[:, 1] * NS).astype(np.int64), rows[:, 2:] * [1, 1, -1]


def samples(t: np.ndarray, xyz: np.ndarray) -> tuple[Tensor, np.ndarray]:
    if (
        t.ndim != 1 or t.dtype != np.int64 or len(t) < 3 or np.any(np.diff(t) <= 0)
        or xyz.shape != (len(t), 3) or not np.isfinite(xyz).all() or t[-1] - t[2] < 2 * NS
    ):
        raise ValueError("Invalid measurements or clock")
    v = (xyz[2:] - xyz[:-2]) / ((t[2:] - t[:-2])[:, None] / NS)
    issue = np.arange(t[2] + NS, t[-1] - NS + 1, NS)
    requested = issue[:, None, None] + np.arange(5)[:, None] * (NS // 4) + np.array(OFFSETS) * (NS // 20)
    idx = np.searchsorted(t[2:], requested, side="right") - 1
    ages = requested - t[2:][idx]
    if idx.min() < 0 or ages.min() < 0 or ages[:, -1, -1].max() >= NS:
        raise ValueError("Unobserved history or stale outcome")
    return torch.as_tensor(v[idx], dtype=torch.float32), ages


def inventory(folder: Path) -> tuple[list[Path], list[str]]:
    paths = sorted(folder.glob("field_test_trajs/*/*/*_cf*.csv"))
    files = {str(p.relative_to(folder)): digest(p) for p in paths}
    if sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != INVENTORY:
        raise ValueError("Expected the pinned 240 per-drone files")
    unique, duplicates = [], []
    seen: set[str] = set()
    for p in paths:
        h = files[str(p.relative_to(folder))]
        if h in seen:
            if p.parent.name != "S1_C1_H0.6_D2" or not p.name.startswith("S1_C1_H0.5_D2_"):
                raise ValueError("Unexpected duplicate")
            duplicates.append(str(p.relative_to(folder)))
            continue
        if not p.name.startswith(p.parent.name + "_"):
            raise ValueError("Wrong experiment folder")
        seen.add(h)
        unique.append(p)
    if len(unique) != 238 or len({p.parent for p in unique}) != 47:
        raise ValueError("Experiment membership changed")
    return unique, duplicates


def moving(xyz: np.ndarray) -> set[bytes]:
    """Fingerprint exact moving five-second windows at ten samples per second."""
    a = np.ascontiguousarray(xyz, dtype=np.float32)
    counts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1) > 0.001)]
    return {sha256(a[i:i+50].tobytes()).digest() for i in np.flatnonzero(counts[49:] > counts[:-49])}


def check_training(root: Path, seen: set[bytes]) -> None:
    path = root / "centered-run-183/motion.pt"
    if digest(path) != CHECKPOINT:
        raise ValueError("Wrong reference training corpus")
    known = torch.load(path, map_location="cpu", weights_only=True)["hashes"]
    banks, dev, _, _ = load_sets(root, known)
    for x in [t for bank in banks for t in bank] + dev:
        for phase in (0, 1):
            if moving(x[phase::2, :3].numpy()) & seen:
                raise ValueError("Overlap with prior training data")
    folder = root / "external/px4forecast"
    for split in audit(folder).values():
        for key in split:
            with np.load(folder / "data/flights" / (key + ".npz"), allow_pickle=False) as f:
                t, xyz = f["position_timestamp_us"], f["position_value"]
            at = np.arange(t[0], t[-1] + 1, 100000)
            ids = np.searchsorted(t, at, side="right") - 1
            if moving(xyz[ids][:, [1, 2, 0]] * [1, -1, -1]) & seen:
                raise ValueError("PX4 position overlap")


def data(root: Path) -> tuple[dict[str, Tensor], dict]:
    folder = root / "external/uam"
    paths, duplicates = inventory(folder)
    records, stats = {}, {}
    seen: set[bytes] = set()
    for path in paths:
        t, xyz = read_positions(path)
        name = path.parent.name + "/" + path.stem
        h = moving(xyz)
        if h & seen:
            raise ValueError("Repeated trajectory window")
        seen.update(h)
        x, age = samples(t, xyz)
        stamped = bool(re.search(r"\+\d+_cf\d+$", path.stem))
        if not stamped and (t[0] != 0 or np.any(np.diff(t) != NS // 10)):
            raise ValueError("Unrecognized recording format")
        records[name] = x
        stats[name] = dict(
            sha256=digest(path), rows=len(t), n=len(x), capture_stamp=stamped,
            max_history_age_ns=int(age[:, 0].max()), max_target_age_ns=int(age[:, -1, -1].max()),
        )
    if sum(1 for r in stats.values() if r["capture_stamp"]) != 230:
        raise ValueError("Unexpected clock count")
    check_training(root, seen)
    return records, dict(files=stats, duplicates=duplicates, checked_windows=len(seen), inventory=INVENTORY)


def restore(root: Path) -> dict[str, AxisForecast]:
    models = {}
    for arm, expected in MODELS.items():
        net = AxisForecast().eval().requires_grad_(False)
        path = root / "axis-extended-01" / (arm + ".pt")
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if fingerprint(net) != expected:
            raise ValueError("Unexpected JEPA weights")
        models[arm] = net
    return models


@torch.no_grad()
def predict(name: str, x: Tensor, prior: AxisForecast, model: AxisForecast) -> list[dict]:
    history = x[:, 0]
    now, y = directions(history[:, -1]), directions(x[:, -1, -1])
    scores = [m(history, 4)[:, -1] for m in (prior, model)]
    return decisions(name, scores, (history, history, now, y, scores[0].argmax(1)))


def gate(arms: dict) -> bool:
    a = arms["changes"]
    return bool(
        a["metrics_passed"] and a["enough_support"]
        and a["adaptive"]["correct"] >= max(a["control"]["correct"], arms["natural"]["adaptive"]["correct"])
    )


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    records, meta = data(root)
    prior = prior_model(root / "axis-01/axis-4.pt")
    models = restore(root)
    out.mkdir(exist_ok=False)
    results: dict[str, dict] = {"all": {}, "native": {}}
    traces = {}
    for arm, net in models.items():
        events = []
        path = out / f"{arm}.jsonl"
        with path.open("x") as f:
            for i, (k, x) in enumerate(records.items(), start=1):
                rows = predict(k, x, prior, net)
                if rows != predict(k, x, prior, net):
                    raise ValueError("Inconsistent replay")
                events.extend(rows)
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                if i % 20 == 0 or i == len(records):
                    f.flush()
                    s = assess(events)["adaptive"]
                    report(dataset=arm + " " + str(i) + "/238", n=s["n"],
                           accuracy=s["accuracy"], changed=s["changed"])
        traces[arm] = digest(path)
        for subset in results:
            sample = [r for r in events if subset == "all" or meta["files"][r["file"]]["capture_stamp"]]
            sessions = len({r["file"].split("/")[0] for r in sample})
            results[subset][arm] = dict(**assess(sample), interval=confidence(sample), sessions=sessions)
    if {k: fingerprint(m) for k, m in models.items()} != MODELS:
        raise ValueError("Changed weights")
    summary = dict(
        **meta, models=MODELS, traces=traces, scores=results, replay_identical=True, deployed=False,
        passed=all(gate(s) for s in results.values()),
    )
    tmp = out / "results.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
