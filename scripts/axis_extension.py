"""Test a new motion JEPA on six training sources and score prequentially.

Run after axis_flight and px4_trial. Reuse prior evaluation files to verify the
clock and baseline. No held-out observation participates in optimizer steps.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .axis_flight import AxisForecast, HZ, OFFSETS, fit, windows
from .climb_transfer import assess
from .flight_recall import report
from .marker_flight import confidence
from .pelican_flight import load_sets
from .px4_trial import audit, clock, verify_windows
from .recorded_words import digest
from .stereo_flight import prior_model
from .temporal_flight import decisions
from .train_flight import directions
from .world_adapter import fingerprint

ARMS = ("natural", "changes")


def anchored(v: Tensor, ticks: Tensor) -> Tensor:
    """PX4 clock returns a 200 Hz previous-event view. Use the same 20 Hz offsets."""
    idx = ticks[:, None, None] + torch.arange(5)[:, None] * 50 + torch.tensor(OFFSETS) * 10
    if idx.min() < 0 or idx.max() >= len(v):
        raise ValueError("Missing observations")
    return v[idx]


def recordings(folder: Path, group: dict[str, np.ndarray]) -> dict[str, Tensor]:
    data = {}
    for name, ticks in group.items():
        with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as f:
            velocity, t, _ = clock(f["velocity_timestamp_us"], f["velocity_value"], ticks)
        data[name] = anchored(velocity, t)
    return data


def train(root: Path, out: Path) -> None:
    folder = root / "external/px4forecast"
    splits = audit(folder)
    verify_windows(root, splits)
    known = torch.load(root / "centered-run-183/motion.pt", weights_only=True, map_location="cpu")["hashes"]
    banks, dev, _, sources = load_sets(root, known)
    if json.loads(json.dumps(sources)) != json.loads((root / "pelican-01/sources.json").read_bytes()):
        raise ValueError("Unrecognized flight set")
    sizes = [len(g) for g in banks] + [len(splits["train"])]
    # A gap in Vicon tracking starts a new segment of the same UTIAS trial.
    manual = [v for v in sources["utias"].values() if v["partition"] == "training"]
    if sizes[3] != sum(v["segments"] for v in manual):
        raise ValueError("Incorrect count of continuous segments")
    sizes[3] = len(manual)
    if sizes != [5, 18, 30, 8, 36, 162]:
        raise ValueError("Changed training sources")
    groups = [torch.cat([windows(v, 1, int(i == 4)) for v in g]) for i, g in enumerate(banks)]
    groups.append(torch.cat(list(recordings(folder, splits["train"]).values())))
    valid = torch.cat([windows(b, HZ, 0) for b in dev])
    extra = torch.cat(list(recordings(folder, splits["validation"]).values()))
    if len(groups[-1]) != 18552 or len(extra) != 4940:
        raise ValueError("PX4 development count changed")
    out.mkdir(exist_ok=False)
    selected = {}
    for arm in ARMS:
        model, epoch = fit(groups, valid, 4, additional=extra, emphasize=arm == "changes")
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        selected[arm] = dict(epoch=epoch, sha=digest(path), model=fingerprint(model))
    meta = dict(selected=selected, training=sizes, windows=list(map(len, groups)),
                development=[len(valid), len(extra)], parameters=sum(p.numel() for p in model.parameters()))
    (out / "selection.json").write_text(json.dumps(meta, allow_nan=False))


@torch.no_grad()
def replay(
    name: str, samples: Tensor, reference: list[dict], prior: AxisForecast, model: AxisForecast, lag: int
) -> list[dict]:
    history = samples[:, 0]
    now, actual = directions(history[:, -1]), directions(samples[:, -1, -1])
    logits = [torch.cat([m(x, 4)[:, -1] for x in history.split(128)]) for m in (prior, model)]
    events = decisions(name, logits, (history, history, now, actual, logits[0].argmax(1)), lag=lag)
    for r, baseline in zip(events, reference, strict=True):
        if (
            any(r[k] != baseline[k] for k in ("file", "t", "now", "actual"))
            or r["control"] != baseline["fixed"] or r["control_online"] != baseline["adaptive"]
        ):
            raise ValueError("Prior, predictions or target timing changed")
    return events


def reference_rows(root: Path, key: str) -> dict[str, list[dict]]:
    prior = root / "axis-01" / (key + ".jsonl")
    if key == "px4":
        prior = root / "px4-01/px4-joint.jsonl"
    rows: dict[str, list[dict]] = defaultdict(list)
    for line in prior.read_bytes().splitlines():
        r = json.loads(line)
        if key == "px4":
            r["fixed"], r["adaptive"] = r["control"], r["control_online"]
        rows[r["file"]].append(r)
    return rows


def evaluate(root: Path, out: Path) -> None:
    meta = json.loads((out / "selection.json").read_bytes())
    models = {}
    for arm in ARMS:
        row = meta["selected"][arm]
        path = out / (arm + ".pt")
        net = AxisForecast().eval().requires_grad_(False)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if digest(path) != row["sha"] or fingerprint(net) != row["model"]:
            raise ValueError("Weights changed after selection")
        models[arm] = net
    prior = prior_model(root / "axis-01/axis-4.pt")
    known = torch.load(root / "centered-run-183/motion.pt", weights_only=True, map_location="cpu")["hashes"]
    _, _, tests, sources = load_sets(root, known)
    if json.loads(json.dumps(sources)) != json.loads((root / "pelican-01/sources.json").read_bytes()):
        raise ValueError("Unrecognized benchmark")
    groups = {key: {k: windows(t, HZ, int(key == "pelican")) for k, t in v.items()}
              for key, v in tests.items()}
    folder = root / "external/px4forecast"
    groups["px4"] = recordings(folder, audit(folder)["test"])
    scores: dict[str, dict] = {}
    for key, group in groups.items():
        scores[key] = {}
        refs = reference_rows(root, key)
        if set(refs) != set(group):
            raise ValueError("Flight membership changed")
        for arm, model in models.items():
            events = []
            for k, trajectory in group.items():
                lag = 2 if key == "pelican" else 1
                rows = replay(k, trajectory, refs[k], prior, model, lag)
                if rows != replay(k, trajectory, refs[k], prior, model, lag):
                    raise ValueError("Repeated forecast mismatch")
                events.extend(rows)
            trace = out / f"{key}-{arm}.jsonl"
            trace.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in events))
            scores[key][arm] = dict(**assess(events), interval=confidence(events), trace=digest(trace))
            m = scores[key][arm]["adaptive"]
            report(dataset=key + " / " + arm, n=m["n"], accuracy=m["accuracy"], changed=m["changed"])
    passed = all(
        d["changes"]["metrics_passed"] and d["changes"]["adaptive"]["correct"] >= max(
            d["changes"]["control"]["correct"], 249 if key == "euroc" else 0
        ) for key, d in scores.items()
    )
    result = dict(**meta, scores=scores, metrics_passed=passed, independent=False,
                  replay_identical=True, deployed=False)
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--mode", choices=("train", "score", "all"), default="all")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.mode != "score":
        train(args.root, args.out)
    if args.mode != "train":
        evaluate(args.root, args.out)
