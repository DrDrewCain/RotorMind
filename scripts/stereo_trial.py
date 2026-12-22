"""Matched motion, attitude and stereo trials with chronological feedback."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import Tensor

from .climb_transfer import assess
from .flight_recall import report
from .inertial_replay import audit
from .marker_flight import confidence
from .recorded_eval import TEST, TRAIN, VALIDATION
from .recorded_words import digest
from .stereo_flight import (
    ARMS, CHANNELS, SEEDS, PRIOR_HASH, Example, Forecast, Scale, fit, join, prior_model, sample,
)
from .temporal_flight import decisions
from .world_adapter import fingerprint


def validate_data(root: Path) -> None:
    records = audit(root / "euroc", root / "external/eth-imu")
    if len({row[0] for row in records.values()}) != len(TRAIN + VALIDATION + TEST):
        raise ValueError("Repeated trajectory")


def train(root: Path, bank: Path, out: Path, arm: str) -> None:
    validate_data(root)
    net = prior_model(root / "axis-01/axis-4.pt")
    train_data = join([sample(root, k, net, bank, arm) for k in TRAIN])
    dev = join([sample(root, k, net, bank, arm) for k in VALIDATION])
    if len(dev.x) != 200 or len(train_data.x) != len(train_data.y):
        raise ValueError("Invalid split")
    scale = Scale.from_training(train_data.x)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for seed in SEEDS:
        model, epoch = fit(train_data, dev, scale, arm, seed)
        checkpoints.append(dict(
            state=model.state_dict(), selected=epoch, seed=seed, digest=fingerprint(model)
        ))
    payload = dict(
        prior=PRIOR_HASH, models=checkpoints, mean=scale.mean, std=scale.std, arm=arm,
        train=len(train_data.y), dev=len(dev.y),
    )
    target = out / (arm + ".pt")
    temp = target.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(target)


@torch.no_grad()
def scores(checkpoint: dict, batch: Example) -> Tensor:
    scale = Scale(checkpoint["mean"], checkpoint["std"])
    x = scale.apply(batch.x)
    votes = []
    if tuple(row["seed"] for row in checkpoint["models"]) != SEEDS:
        raise ValueError("Changed ensemble")
    for row in checkpoint["models"]:
        net = Forecast(x.size(2)).eval()
        net.load_state_dict(row["state"])
        if fingerprint(net) != row["digest"]:
            raise ValueError("Changed weights")
        votes.append(net(x, batch.prior, batch.now))
    return torch.stack(votes).mean(0)


def use_depth(x: Tensor, vision: Tensor, motion: Tensor) -> Tensor:
    """Retain every decision even when only the older image is available."""
    available = x[:, 0, -2 * CHANNELS] > 0
    return torch.where(available[:, None], vision, motion)


def replay(name: str, logits: Tensor, data: Example, reference: list[dict]) -> list[dict]:
    if len(logits) != len(reference):
        raise ValueError("Missing forecast")
    batch = (data.x, data.x, data.now, data.y, data.prior.argmax(1))
    rows = decisions(name, [data.prior, logits], batch)
    for row, ref in zip(rows, reference, strict=True):
        expected = ("file", "t", "now", "actual")
        if (
            any(row[k] != ref[k] for k in expected)
            or row["control_online"] != ref["adaptive"] or row["control"] != ref["fixed"]
        ):
            raise ValueError("Prior or target mismatch")
    return rows


def check_frames(root: Path, bank: Path) -> dict:
    """Block exact overlap of either camera across flights, including resized pixels."""
    stats = {}
    seen: dict[str, str] = {}
    for name in TRAIN + VALIDATION + TEST:
        data = json.loads((bank / (name + ".json")).read_bytes())
        folder = root / "external/vision-eth" / name
        manifest = json.loads((folder / "meta.json").read_bytes())
        if (
            data["source"] != digest(folder / "meta.json")
            or manifest["reference"] != digest(root / "euroc" / (name + ".csv"))
            or manifest["sha_pairs"] != digest(folder / "pair.zip")
            or data["pairs"] != len(manifest["frames"])
            or data["sha"] != digest(bank / (name + ".pt"))
        ):
            raise ValueError("Changed frames")
        for _, _, _, left, right in manifest["frames"]:
            if any(seen.setdefault(h, name) != name for h in left + right):
                raise ValueError("Shared image across flights")
        stats[name] = data
    return stats


def evaluate(root: Path, bank: Path, out: Path) -> None:
    validate_data(root)
    frames = check_frames(root, bank)
    network = prior_model(root / "axis-01/axis-4.pt")
    refs: dict[str, list[dict]] = defaultdict(list)
    for line in (root / "axis-01/euroc.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        refs[row["file"]].append(row)
    if tuple(refs) != TEST or sum(map(len, refs.values())) != 448:
        raise ValueError("Reference membership changed")
    results = {}
    motion: dict[str, Tensor] = {}
    for arm in ARMS:
        path = out / (arm + ".pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["prior"] != PRIOR_HASH or ckpt["arm"] != arm:
            raise ValueError("Wrong checkpoint")
        events = []
        for name in TEST:
            batch = sample(root, name, network, bank, arm)
            first, second = scores(ckpt, batch), scores(ckpt, batch)
            if arm == "motion":
                motion[name] = first
            elif arm == "stereo":
                first = use_depth(batch.x, first, motion[name])
                second = use_depth(batch.x, second, motion[name])
            rows = replay(name, first, batch, refs[name])
            if rows != replay(name, second, batch, refs[name]):
                raise ValueError("Replay instability")
            events.extend(rows)
        trace = out / (arm + ".jsonl")
        trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in events))
        results[arm] = dict(
            **assess(events), interval=confidence(events), checkpoint=digest(path), events=digest(trace),
            epochs=[m["selected"] for m in ckpt["models"]], train=ckpt["train"], dev=ckpt["dev"],
        )
        r = results[arm]["adaptive"]
        report(dataset=arm, n=r["n"], accuracy=r["accuracy"], changed=r["changed"])
    if fingerprint(network) != PRIOR_HASH:
        raise ValueError("Changed prior model")
    metrics = results["stereo"]
    passed = metrics["metrics_passed"] and metrics["adaptive"]["correct"] >= 249
    data = dict(
        scores=results, original_gate=passed, frames=frames, prior=PRIOR_HASH,
        independent=False, deployed=False, replay_identical=True,
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("bank", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("mode", choices=(*ARMS, "score", "all"))
    args = cli.parse_args()
    torch.set_num_threads(2)
    for condition in ARMS:
        if args.mode in (condition, "all"):
            train(args.root, args.bank, args.out, condition)
    if args.mode in ("all", "score"):
        evaluate(args.root, args.bank, args.out)
