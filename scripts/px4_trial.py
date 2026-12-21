"""Transfer the route-free JEPA to PX4Forecast v1.1.3, T1 velocity observations.

Xiao Hu, Zichun Chen, Yanxing Wu and Shuo Sun, CC BY 4.0.
https://huggingface.co/datasets/hux062303/PX4Forecast-v1.1/tree/v1.1.3
Keep the original ATTRIBUTION.jsonl. Use the published anchors, a RotorMind
direction label and onboard state, not a claim of ground-truth positioning.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .axis_flight import AxisForecast
from .climb_transfer import assess
from .diagnose_recorded import read, summary
from .dronepropa import check_overlap
from .flight_recall import report
from .freestyle_replay import CHECKPOINT
from .marker_flight import confidence
from .pelican_flight import load_sets
from .recorded_eval import TRAIN, VALIDATION, TEST
from .recorded_words import digest
from .stereo_flight import Example, Forecast, HZ, Scale, join, prior_model, velocity_example
from .temporal_flight import decisions
from .world_adapter import fingerprint

CHECKSUM = "a078f36de5f0fd868e412a0abd7cabf043f2da0844649ea92419701118091111"
SPLITS = {"train": 164, "validation": 41, "calibration": 28, "test": 40}
ARMS = ("euroc", "px4", "joint")
SECOND = 1_000_000


def eligible(airframe: str, board: str) -> bool:
    excluded = re.compile(r"simulat|gazebo|(?:^|[-_ ])(?:sih|sitl|hil|hitl|sim|unknown)(?:$|[-_ ])", re.I)
    return all(s.strip() and not excluded.search(s) for s in [board, airframe])


def clock(stamps: np.ndarray, velocity: np.ndarray, anchors: np.ndarray) -> tuple[Tensor, Tensor, int]:
    """Gather native events. Every lookup uses the most recent measurement at that time."""
    if (
        stamps.dtype != np.int64 or stamps.ndim != 1 or not len(stamps) or (np.diff(stamps) <= 0).any()
        or anchors.dtype != np.int64 or anchors.ndim != 1 or not len(anchors)
        or np.any(np.diff(anchors) != SECOND) or velocity.shape != (len(stamps), 3)
        or anchors[0] - stamps[0] < 12 * SECOND or anchors[-1] + SECOND > stamps[-1]
    ):
        raise ValueError("Incomplete native stream or invalid prediction clock")
    requested = np.arange(anchors[0] - 12 * SECOND, anchors[-1] + SECOND + 1, 5000)
    ids = np.searchsorted(stamps, requested, side="right") - 1
    lag = requested - stamps[ids]
    ticks = 2400 + torch.arange(len(anchors)) * 200
    issue = ticks.numpy()
    if np.any(lag < 0) or np.any(stamps[ids[issue + 200]] <= anchors):
        raise ValueError("Noncausal input or stale outcome")
    observed = velocity[ids][:, [1, 2, 0]] * np.array([1, -1, -1], dtype=np.float32)
    if not np.isfinite(observed).all():
        raise ValueError("Missing velocity")
    return torch.as_tensor(observed, dtype=torch.float32), ticks, int(lag[2400::200].max())


def audit(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    ledger = folder / "checksums.sha256"
    if digest(ledger) != CHECKSUM:
        raise ValueError("Unknown PX4Forecast release")
    expected = {p: h for h, p in (s.split(None, 1) for s in ledger.read_text().splitlines())}
    for path in ["ATTRIBUTION.jsonl", "data/anchors.npz", "metadata/corpus_manifest.json", "metadata/quality_audit.json"]:
        if digest(folder / path) != expected[path]:
            raise ValueError("Release metadata changed")
    info = json.loads((folder / "metadata/corpus_manifest.json").read_bytes())["records"]
    originals = [json.loads(s) for s in (folder / "ATTRIBUTION.jsonl").read_bytes().splitlines()]
    keys = {r["flight_id"] for r in info}
    if (
        len(keys) != 273 or len(originals) != 273 or len({r["source_log_id"] for r in originals}) != 273
        or {r["derived_flight_id"] for r in originals} != keys
        or len({r["vehicle_group"] for r in info}) != 273
        or len({r["stream_sha256"] for r in info}) != 273 or Counter(r["split"] for r in info) != SPLITS
    ):
        raise ValueError("Repeated or missing source, vehicle or split")
    groups: dict[str, dict[str, np.ndarray]] = {s: {} for s in SPLITS}
    sessions: dict[str, str] = {}
    with np.load(folder / "data/anchors.npz", allow_pickle=False) as src:
        a = {key: src[key] for key in src.files}
    if len(a["flight_id"]) != 31523 or not a["state_consistent"].all():
        raise ValueError("Anchor set changed")
    for row in info:
        name, split = row["flight_id"], row["split"]
        if not re.fullmatch("px4ccby-[a-f0-9]{16}", name):
            raise ValueError("Invalid flight key")
        path = f"data/flights/{name}.npz"
        if not expected[path] == row["stream_sha256"] == digest(folder / path):
            raise ValueError("Telemetry checksum failed")
        sel = a["flight_id"] == name
        ticks = a["anchor_timestamp_us"][sel]
        if (
            len(ticks) != row["anchor_count"] or np.any(np.diff(ticks) != SECOND)
            or set(a["vehicle_group"][sel]) != {row["vehicle_group"]}
            or set(a["split_label"][sel]) != {split}
            or set(a["airframe_family"][sel]) != {row["airframe_family"]}
        ):
            raise ValueError("Anchor or group mismatch")
        for session in set(a["session_id"][sel]):
            if sessions.setdefault(str(session), split) != split:
                raise ValueError("Shared session")
        if eligible(row["airframe_family"], row["controller_family"]):
            groups[split][name] = ticks
    if {s: len(g) for s, g in groups.items()} != {**SPLITS, "train": 162}:
        raise ValueError("Source exclusions changed")
    return groups


def verify_windows(root: Path, groups: dict[str, dict[str, np.ndarray]]) -> None:
    """Only compare position fingerprints. No test outcomes enter preprocessing."""
    parent = root / "centered-run-183/motion.pt"
    if digest(parent) != CHECKPOINT:
        raise ValueError("Unexpected training history")
    known = torch.load(parent, weights_only=True, map_location="cpu")["hashes"]
    train, dev, held, _ = load_sets(root, known)
    library = [v for group in train for v in group] + dev + [t for g in held.values() for t in g.values()]
    for files in groups.values():
        new: list[Tensor] = []
        for name in files:
            with np.load(root / "external/px4forecast/data/flights" / (name + ".npz"), allow_pickle=False) as f:
                t = f["position_timestamp_us"]
                xyz = f["position_value"]
                # Airborne boundaries precede the first published fix by up to one sample.
                # This grid is only for duplicate detection and never selects prediction times.
                grid = np.arange(t[0], t[-1] + 1, 50_000)
            if np.any(np.diff(t) <= 0) or not np.isfinite(xyz).all():
                raise ValueError("Invalid position clock")
            ids = np.searchsorted(t, grid, side="right") - 1
            new.append(torch.as_tensor(xyz[ids][:, [1, 2, 0]], dtype=torch.float32) * torch.tensor([1, -1, -1]))
        check_overlap(library, new)
        library.extend(new)


@torch.no_grad()
def measure(folder: Path, name: str, ticks: np.ndarray, model: AxisForecast) -> tuple[Example, int]:
    with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as log:
        v, t, lag = clock(log["velocity_timestamp_us"], log["velocity_value"], ticks)
    return velocity_example(v, t, model), lag


def indices(sizes: list[int], gen: torch.Generator) -> Tensor:
    if len(sizes) not in (1, 2) or min(sizes) < 1:
        raise ValueError("One or two nonempty sources required")
    n = 128 // len(sizes)
    return torch.cat([
        sum(sizes[:i]) + torch.randint(size, (n,), generator=gen) for i, size in enumerate(sizes)
    ])


def fit(
    arm: str, train: list[Example], dev: list[Example], epochs: int = 32, updates: int = 24
) -> tuple[Forecast, Scale, int]:
    torch.manual_seed(1753)
    gen = torch.Generator().manual_seed(1753)
    rows = join(train)
    sizes = [len(b.y) for b in train]
    scale = Scale.from_training(rows.x)
    x = scale.apply(rows.x)
    valid = [scale.apply(b.x) for b in dev]
    net = Forecast(x.size(-1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * updates)
    weights = x.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1])
    best = -1.0
    selected = 0
    report(epoch=0, arm=arm, train=len(x), validation=sum(len(b.x) for b in dev), seed=1753)
    for epoch in range(1, epochs + 1):
        net.train()
        for _ in range(updates):
            ids = indices(sizes, gen)
            logits = net(x[ids], rows.prior[ids], rows.now[ids])
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(logits, rows.y[ids], weight=weights).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            metrics = [
                summary(b.y, b.now, net(z, b.prior, b.now).argmax(1))
                for b, z in zip(dev, valid, strict=True)
            ]
        change = [m["changed"]["correct"] / max(1, m["changed"]["n"]) for m in metrics]
        acc = [m["accuracy"] for m in metrics]
        macro = [m["macroRecall"] for m in metrics]
        score = np.mean(acc) + 0.25 * (np.mean(macro) + np.mean(change))
        report(epoch=epoch, epochs=epochs, arm=arm, one_second=float(np.mean(acc)),
               macro=float(np.mean(macro)), change=change, by_source=acc)
        if score > best:
            best, selected, params = float(score), epoch, deepcopy(net.state_dict())
    if selected == 0:
        raise ValueError("No finite development score")
    net.load_state_dict(params)
    report(selected=selected, arm=arm)
    return net.eval().requires_grad_(False), scale, selected


def original(root: Path, key: str, base: AxisForecast) -> Example:
    if key not in TRAIN + VALIDATION + TEST:
        raise ValueError("Unknown recording")
    v = read((root / "euroc" / (key + ".csv")).read_bytes()).velocity
    ticks = torch.arange(HZ, len(v) - HZ, 50 if key in TRAIN else HZ)
    return velocity_example(v, ticks, base)


def px_set(
    folder: Path, group: dict[str, np.ndarray], base: AxisForecast
) -> tuple[dict[str, Example], int]:
    streams = {}
    age = 0
    for name, ticks in group.items():
        streams[name], lag = measure(folder, name, ticks, base)
        age = max(age, lag)
    return streams, age


@torch.no_grad()
def score(
    streams: dict[str, Example], checkpoint: dict, refs: dict[str, list[dict]] | None
) -> list[dict]:
    net = Forecast(len(checkpoint["mean"])).eval()
    net.load_state_dict(checkpoint["model"])
    if checkpoint["hash"] != fingerprint(net):
        raise ValueError("Checkpoint drift")
    scale = Scale(checkpoint["mean"], checkpoint["std"])
    events = []
    for name, b in streams.items():
        out = net(scale.apply(b.x), b.prior, b.now)
        batch = b.x, b.x, b.now, b.y, b.prior.argmax(1)
        rows = decisions(name, [b.prior, out], batch)
        if refs is not None:
            for row, saved in zip(rows, refs[name], strict=True):
                if (
                    any(row[k] != saved[k] for k in ["t", "now", "actual", "file"])
                    or row["control_online"] != saved["adaptive"] or row["control"] != saved["fixed"]
                ):
                    raise ValueError("Unmatched recorded flight")
        events.extend(rows)
    return events


def run(root: Path, dest: Path) -> None:
    torch.set_num_threads(2)
    folder = root / "external/px4forecast"
    splits = audit(folder)
    verify_windows(root, splits)
    base = prior_model(root / "axis-01/axis-4.pt")
    old_train = join([original(root, k, base) for k in TRAIN])
    old_dev = join([original(root, k, base) for k in VALIDATION])
    px_train, train_age = px_set(folder, splits["train"], base)
    px_dev, dev_age = px_set(folder, splits["validation"], base)
    a, b = join(list(px_train.values())), join(list(px_dev.values()))
    if len(a.y) != 18552 or len(b.y) != 4940 or a.x.size(-1) != old_train.x.size(-1):
        raise ValueError("Incomplete training data or feature mismatch")
    dest.mkdir(exist_ok=False)
    chosen = {}
    for arm, train, dev in [
        ("euroc", [old_train], [old_dev]), ("px4", [a], [b]), ("joint", [old_train, a], [old_dev, b])
    ]:
        net, scale, epoch = fit(arm, train, dev)
        path = dest / (arm + ".pt")
        torch.save(dict(model=net.state_dict(), hash=fingerprint(net), mean=scale.mean, std=scale.std), path)
        chosen[arm] = dict(epoch=epoch, sha=digest(path))
    (dest / "selection.json").write_text(json.dumps(chosen))
    # No test velocity, targets or predictions have been loaded during fitting.
    test, test_age = px_set(folder, splits["test"], base)
    old = {k: original(root, k, base) for k in TEST}
    refs: dict[str, list[dict]] = {k: [] for k in TEST}
    for line in (root / "axis-01/euroc.jsonl").read_bytes().splitlines():
        item = json.loads(line)
        refs[item["file"]].append(item)
    results: dict[str, dict] = {}
    for key, streams, count in (("px4", test, 3630), ("euroc", old, 448)):
        results[key] = {}
        for arm in ARMS:
            path = dest / (arm + ".pt")
            if digest(path) != chosen[arm]["sha"]:
                raise ValueError("Post-selection drift")
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            ref = refs if key == "euroc" else None
            rows = score(streams, loaded, ref)
            if len(rows) != count or rows != score(streams, loaded, ref):
                raise ValueError("Non-reproducible replay")
            events = dest / f"{key}-{arm}.jsonl"
            events.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            results[key][arm] = dict(**assess(rows), interval=confidence(rows), trace=digest(events))
            r = results[key][arm]["adaptive"]
            report(dataset=key + " / " + arm, accuracy=r["accuracy"], n=r["n"], changed=r["changed"])
    gate = all(
        results[k]["joint"]["metrics_passed"]
        and results[k]["joint"]["adaptive"]["correct"] >= max(
            results[k]["joint"]["jepa"]["correct"], 249 if k == "euroc" else 0
        )
        for k in results
    ) and results["px4"]["joint"]["enough_support"]
    data = dict(
        splits={k: [len(v), sum(map(len, v.values()))] for k, v in splits.items()},
        max_age_us=[train_age, dev_age, test_age], selected=chosen, scores=results,
        checksum=CHECKSUM, replay_identical=True, gate=gate, deployed=False,
        physical_provenance_verified=False, calibration_scored=False,
    )
    temp = dest / "results.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(dest / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.root, args.output)
