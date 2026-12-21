"""Compare matched velocity and orientation readouts on two pinned forecast clocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .diagnose_recorded import Track, read
from .flight_recall import report
from .inertial_replay import audit as audit_eth
from .px4_trial import audit, clock, verify_windows
from .recorded_eval import TRAIN, VALIDATION, TEST
from .recorded_words import digest
from .sequence_flight import Batch, Window, fit_readout
from .sequence_trial import references, metrics, replay
from .swarm_field import restore, MODELS
from .tilt_flight import ARMS, TiltReadout, calibrate, px4_normal, prepare, regular, window
from .world_adapter import fingerprint

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/tilt-policy.json"


def euroc(root: Path, keys: tuple[str, ...]) -> dict[str, Track]:
    return {k: read((root / "euroc" / (k + ".csv")).read_bytes()) for k in keys}


def px4(folder: Path, keys: dict[str, np.ndarray]) -> dict[str, Window]:
    result = {}
    for k, anchors in keys.items():
        with np.load(folder / "data/flights" / (k + ".npz"), allow_pickle=False) as f:
            v, t, _ = clock(f["velocity_timestamp_us"], f["velocity_value"], anchors)
            at = anchors[:, None] + np.arange(-20, 1) * 50000
            n, fresh = px4_normal(f["attitude_timestamp_us"], f["attitude_value"], at)
        result[k] = window(v, t, n, fresh)
    return result


def train(root: Path, out: Path) -> None:
    folder = root / "external/px4forecast"
    audit_eth(root / "euroc", root / "external/eth-imu")
    splits = audit(folder)
    verify_windows(root, splits)
    prior = restore(root)["natural"]
    logs = euroc(root, TRAIN)
    axis = calibrate([(a.velocity, a.attitude) for a in logs.values()])

    def groups(tracks: dict[str, Track], split: str, stride: int) -> list[Batch]:
        eu = prepare(
            [regular(a.velocity, a.attitude, axis, stride) for a in tracks.values()], prior
        )
        px = prepare(list(px4(folder, splits[split]).values()), prior)
        return [eu, px]

    train_sets = groups(logs, "train", 10)
    dev = groups(euroc(root, VALIDATION), "validation", 200)
    counts = [len(b.target) for b in train_sets + dev]
    if counts != [13613, 18552, 200, 4940]:
        raise ValueError(f"Window count changed: {counts}")
    out.mkdir(exist_ok=False)
    selected = {}
    for arm in ARMS:
        model, epoch = fit_readout(
            train_sets,
            dev,
            arm,
            lambda: TiltReadout(arm == "tilt"),
            epochs=24,
            batches=32,
            per_group=64,
        )
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        selected[arm] = dict(epoch=epoch, sha=digest(path), hash=fingerprint(model))
    if fingerprint(prior) != MODELS["natural"]:
        raise ValueError("JEPA prior changed")
    result = dict(
        selected=selected,
        axis=axis.tolist(),
        windows=counts[:2],
        development=counts[2:],
        base=MODELS["natural"],
        parameters=sum(p.numel() for p in model.parameters()),
        px4_masked=[int((~g.valid).sum()) for g in (train_sets[1], dev[1])],
        policy=digest(POLICY),
    )
    tmp = out / "selection.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out / "selection.json")


def restore_models(out: Path, meta: dict) -> dict[str, TiltReadout]:
    if meta["base"] != MODELS["natural"] or meta["policy"] != digest(POLICY):
        raise ValueError("Policy or base changed")
    nets = {}
    for arm in ARMS:
        path = out / (arm + ".pt")
        spec = meta["selected"][arm]
        if digest(path) != spec["sha"]:
            raise ValueError("Readout changed")
        net = TiltReadout(arm == "tilt").eval().requires_grad_(False)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net) != spec["hash"]:
            raise ValueError("Readout fingerprint changed")
        nets[arm] = net
    return nets


def passed(pair: dict, floor: int = 0) -> bool:
    m = pair["tilt"]
    return bool(
        m["metrics_passed"]
        and m["adaptive"]["correct"]
        >= max(floor, m["control"]["correct"], pair["velocity"]["adaptive"]["correct"])
    )


def evaluate(root: Path, out: Path) -> None:
    meta = json.loads((out / "selection.json").read_bytes())
    nets = restore_models(out, meta)
    prior = restore(root)["natural"]
    audit_eth(root / "euroc", root / "external/eth-imu")
    folder = root / "external/px4forecast"
    data = {
        "euroc": {
            k: regular(a.velocity, a.attitude, torch.tensor(meta["axis"]), 200)
            for k, a in euroc(root, TEST).items()
        },
        "px4": px4(folder, audit(folder)["test"]),
    }
    scores: dict[str, dict] = {}
    for group, records in data.items():
        refs = references(root, group)
        if records.keys() != refs.keys():
            raise ValueError("Unexpected recordings")
        batches = {k: prepare([v], prior) for k, v in records.items()}
        scores[group] = {}
        for arm, net in nets.items():
            rows = []
            for k, b in batches.items():
                events = replay(k, b, net, 1, refs[k])
                if events != replay(k, b, net, 1, refs[k]):
                    raise ValueError("Replay mismatch")
                rows.extend(events)
            if len(rows) != {"euroc": 448, "px4": 3630}[group]:
                raise ValueError("Clock changed")
            trace = out / f"{group}-{arm}.jsonl"
            trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            scores[group][arm] = dict(
                **metrics(rows),
                trace=digest(trace),
                masked=sum(int((~b.valid).sum()) for b in batches.values()),
            )
            value = scores[group][arm]["adaptive"]
            report(
                dataset=group + " / " + arm,
                n=len(rows),
                accuracy=value["accuracy"],
                changed=value["changed"],
            )
    if fingerprint(prior) != meta["base"] or any(
        fingerprint(n) != meta["selected"][a]["hash"] for a, n in nets.items()
    ):
        raise ValueError("Replay affected saved weights")
    result = dict(
        **meta,
        scores=scores,
        metrics_passed=passed(scores["euroc"], 249) and passed(scores["px4"]),
        replay_identical=True,
        independent=False,
        deployed=False,
    )
    tmp = out / "results.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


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
