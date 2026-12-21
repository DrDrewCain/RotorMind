"""Measure what the locked readouts anticipated, only after the live replay has closed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .direction_chain import observe
from .dynamics_trial import Bank, eth, pack, px
from .envelope_trial import aligned
from .flight_load import effort, targets
from .impulse_trial import locked
from .load_trial import SPEC, load_heads, thrust
from .public_flight import read_tracks, track_windows
from .px4_trial import audit
from .recorded_eval import TRAIN, TEST
from .recorded_words import digest
from .tilt_flight import calibrate
from .tilt_trial import euroc
from .turn_trial import save
from .world_adapter import fingerprint


def errors(y: Tensor, load: Tensor, tilt: Tensor, flights: list[str]) -> dict:
    """Mean absolute component error. Repeat predicts zero change from the last quarter."""
    if y.shape != (len(flights), 4, 5) or load.shape != y.shape or tilt.shape != y.shape:
        raise ValueError("Incomplete proxy forecasts")
    predicted, control = load.sinh(), tilt.sinh()
    if not predicted.isfinite().all() or not control.isfinite().all():
        raise ValueError("Invalid proxy prediction")
    report = {}
    for key, cols, unit in (
        ("inclination", slice(3), 1.0),
        ("axial", slice(3, 4), 1.0),
        ("thrust", slice(4, 5), 0.05),
    ):
        truth = y[:, :, cols]
        valid = truth.isfinite().all(2)
        if not valid.any():
            continue
        absolute = {
            "repeat": truth.abs().mean(2) * unit,
            "load": (predicted[:, :, cols] - truth).abs().mean(2) * unit,
        }
        if key != "thrust":
            absolute["tilt"] = (control[:, :, cols] - truth).abs().mean(2) * unit
        summary = []
        for i in range(5):
            mask = valid.clone()
            if i < 4:
                mask[:, :i] = False
                mask[:, i + 1 :] = False
            support = {flights[j].split("/")[0] for j in mask.any(1).nonzero().flatten().tolist()}
            stats = {k: float(v[mask].mean()) for k, v in absolute.items()} if support else {}
            summary.append(dict(n=int(mask.sum()), flights=len(support), **stats))
        report[key] = dict(**summary[-1], quarters=summary[:4])
    return report


def recorded(root: Path, receipts: dict) -> tuple[Bank, Tensor]:
    parts = {}
    refs = []
    for key, r in receipts.items():
        if not r["n"]:
            continue
        path = root / "external/load29/transfer" / (key + ".npz")
        if digest(path) != r["payload"]:
            raise ValueError("Telemetry changed")
        with np.load(path, allow_pickle=False) as f:
            t = f.get("thrust_us", np.empty(0, dtype=np.int64))
            z = f.get("thrust_z", np.empty(0))
        count = 0
        for j, (ts, s) in enumerate(read_tracks(path)):
            anchors, h = track_windows(ts, s)
            parts[f"{key}/{j}"] = h, torch.empty(len(h), 0)
            refs.append(effort(t, z, anchors))
            count += len(h)
        if count != r["n"]:
            raise ValueError("Changed flight length")
    return pack(parts), torch.cat(refs)


@torch.inference_mode()
def measure(root: Path, out: Path) -> None:
    state = json.loads((out / "results.json").read_bytes())
    lock = state["weights"]
    if (
        state["progress"]["stage"] != "Complete"
        or lock != json.loads((out / "lock.json").read_bytes())
        or lock["policy"] != digest(SPEC)
        or digest(out / "fresh.json") != state["fresh"]
    ):
        raise ValueError("Expected a completed replay and original weights")
    _, encoder = locked(root / "edge23-01")
    if fingerprint(encoder) != lock["encoder"]:
        raise ValueError("Unexpected encoder")
    heads = load_heads(out, lock)
    axis = calibrate([(t.velocity, t.attitude) for t in euroc(root, TRAIN).values()])
    folder = root / "external/px4forecast"
    splits = audit(folder)
    groups = {}
    for label in ("euroc", "px4", "calibration", "fresh"):
        ref: Tensor | None = None
        if label == "euroc":
            b = eth(root, TEST, axis)
        elif label == "fresh":
            b, ref = recorded(root, json.loads((out / "fresh.json").read_bytes()))
        else:
            split = "test" if label == "px4" else label
            b = px(folder, splits[split])
            ref = thrust(root, split, b)
        x, route = observe(b, encoder)
        forecasts = {}
        for mode in ("load", "tilt"):
            logits, _, _, forecasts[mode] = heads[mode].outputs(x, route)
            trace = state["progress"]["scores"][label][mode]["trace"]
            rows = aligned(out / mode / (label + "-attention.jsonl"), trace)
            if [r["file"] for r in rows] != b.flights or [r["fixed"] for r in rows] != logits[
                :, -1
            ].argmax(1).tolist():
                raise ValueError("Proxy forecasts do not reproduce the replay")
        groups[label] = errors(
            targets(b.series, ref), forecasts["load"], forecasts["tilt"], b.flights
        )
    save(out, "recovery", dict(source=digest(out / "results.json"), posthoc=True, groups=groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    measure(args.root, args.out)
