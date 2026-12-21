"""Compare short vs long ordered histories on the pinned six-source motion bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .axis_flight import AxisForecast, HZ
from .climb_transfer import assess
from .diagnose_recorded import summary
from .flight_recall import report
from .freestyle_replay import CHECKPOINT
from .marker_flight import confidence
from .pelican_flight import load_sets
from .px4_trial import audit, clock, verify_windows
from .recorded_words import digest
from .sequence_flight import (
    ARMS,
    Batch,
    SequenceReadout,
    Window,
    adapt,
    context,
    fit,
    irregular,
    prepare,
    regular,
    sample,
)
from .swarm_field import MODELS, inventory, read_positions, restore
from .temporal_flight import decisions
from .train_flight import directions
from .world_adapter import fingerprint


def load_trajectories(
    root: Path,
) -> tuple[list[list[Tensor]], list[Tensor], dict[str, dict[str, Tensor]]]:
    previous = root / "centered-run-183/motion.pt"
    if digest(previous) != CHECKPOINT:
        raise ValueError("Unknown flight bank")
    known = torch.load(previous, map_location="cpu", weights_only=True)["hashes"]
    banks, dev, tests, sources = load_sets(root, known)
    if json.loads(json.dumps(sources)) != json.loads(
        (root / "pelican-01/sources.json").read_bytes()
    ):
        raise ValueError("Changed recording IDs")
    return banks, dev, tests


def px_measure(folder: Path, keys: dict[str, np.ndarray]) -> dict[str, Window]:
    result = {}
    for k, ticks in keys.items():
        with np.load(folder / "data/flights" / (k + ".npz"), allow_pickle=False) as data:
            v, t, _ = clock(data["velocity_timestamp_us"], data["velocity_value"], ticks)
        result[k] = sample(v, t, step=10)
    return result


def train(root: Path, out: Path) -> None:
    folder = root / "external/px4forecast"
    splits = audit(folder)
    verify_windows(root, splits)
    banks, dev, _ = load_trajectories(root)
    base = restore(root)["natural"]
    groups = [
        prepare([regular(t[:, 3:], 1, int(i == 4)) for t in g], base) for i, g in enumerate(banks)
    ]
    groups.append(prepare(list(px_measure(folder, splits["train"]).values()), base))
    valid = [
        prepare([regular(t[:, 3:], HZ, 0) for t in dev], base),
        prepare(list(px_measure(folder, splits["validation"]).values()), base),
    ]
    sizes = [len(g.target) for g in groups]
    counts = [len(g.target) for g in valid]
    if sizes != [13613, 27486, 45386, 11933, 207573, 18552] or counts != [200, 4940]:
        raise ValueError("Dataset size drift")
    out.mkdir(exist_ok=False)
    selected = {}
    for arm in ARMS:
        model, epoch = fit(groups, valid, arm)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        selected[arm] = dict(epoch=epoch, sha=digest(path), hash=fingerprint(model))
    if fingerprint(base) != MODELS["natural"]:
        raise ValueError("Frozen JEPA changed")
    manifest = dict(
        selected=selected,
        windows=sizes,
        development=counts,
        base=MODELS["natural"],
        parameters=sum(p.numel() for p in model.parameters()),
    )
    temp = out / "selection.tmp"
    temp.write_text(json.dumps(manifest))
    temp.replace(out / "selection.json")


def restore_readout(out: Path, arm: str, manifest: dict) -> SequenceReadout:
    if arm not in ARMS or manifest["base"] != MODELS["natural"]:
        raise ValueError("Invalid readout")
    path = out / (arm + ".pt")
    spec = manifest["selected"][arm]
    if digest(path) != spec["sha"]:
        raise ValueError("Readout changed after selection")
    model = SequenceReadout(arm == "long").eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if fingerprint(model) != spec["hash"]:
        raise ValueError("Unexpected motion weights")
    return model


@torch.no_grad()
def predict(name: str, batch: Batch, net: SequenceReadout, lag: int) -> list[dict]:
    h, valid, target, prior = batch
    values, _, state = net(h, valid, prior)
    now, y = directions(h[:, -1]), directions(target[:, -1])
    original = prior[:, -1]
    logits = values[:, -1]
    rows = decisions(name, [original, logits], (h, h, now, y, original.argmax(1)), lag=lag)
    features = context(h[:, -1], logits, state)
    pred, count = adapt(logits, features, y, lag)
    if count != max(len(rows) - lag, 0):
        raise ValueError("Feedback applied out of order")
    for i, r in enumerate(rows):
        r["bias"] = r["adaptive"]
        r["adaptive"] = int(pred[i].argmax())
        r["probabilities"] = pred[i].tolist()
        r["feedback"] = i - lag if i >= lag else None
    return rows


def replay(name: str, batch: Batch, net: SequenceReadout, lag: int, ref: list[dict]) -> list[dict]:
    rows = predict(name, batch, net, lag)
    for r, expected in zip(rows, ref, strict=True):
        if (
            any(r[k] != expected[k] for k in ("file", "t", "now", "actual"))
            or r["control"] != expected["fixed"]
            or r["control_online"] != expected["adaptive"]
        ):
            raise ValueError("Original forecast clock or comparison changed")
    return rows


def metrics(rows: list[dict]) -> dict:
    y, current, bias = [torch.tensor([r[k] for r in rows]) for k in ("actual", "now", "bias")]
    return dict(
        **assess(rows),
        bias=summary(y, current, bias),
        interval=confidence(rows),
        updates=sum(r["feedback"] is not None for r in rows),
    )


def references(root: Path, group: str) -> dict[str, list[dict]]:
    from collections import defaultdict

    out: dict[str, list[dict]] = defaultdict(list)
    name = (
        "swarm-field-01/natural.jsonl"
        if group == "swarm"
        else f"axis-extended-01/{group}-natural.jsonl"
    )
    for line in (root / name).read_bytes().splitlines():
        row = json.loads(line)
        out[row["file"]].append(row)
    return out


def evaluate(root: Path, out: Path) -> None:
    meta = json.loads((out / "selection.json").read_bytes())
    models = {k: restore_readout(out, k, meta) for k in ARMS}
    base = restore(root)["natural"]
    _, _, held = load_trajectories(root)
    tests = {
        group: {key: regular(b[:, 3:], HZ, int(group == "pelican")) for key, b in tracks.items()}
        for group, tracks in held.items()
    }
    folder = root / "external/px4forecast"
    tests["px4"] = px_measure(folder, audit(folder)["test"])
    files, _ = inventory(root / "external/uam")
    tests["swarm"] = {f.parent.name + "/" + f.stem: irregular(*read_positions(f)) for f in files}
    scores: dict[str, dict] = {}
    for group, tracks in tests.items():
        refs = references(root, group)
        if set(refs) != set(tracks):
            raise ValueError("Changed flight segments")
        scores[group] = {}
        batches = {k: prepare([sample_data], base) for k, sample_data in tracks.items()}
        lag = 2 if group == "pelican" else 1
        for key, net in models.items():
            rows = []
            for name, batch in batches.items():
                events = replay(name, batch, net, lag, refs[name])
                if events != replay(name, batch, net, lag, refs[name]):
                    raise ValueError("Prequential replay changed")
                rows.extend(events)
            trace = out / f"{group}-{key}.jsonl"
            trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            scores[group][key] = dict(**metrics(rows), trace=digest(trace))
            value = scores[group][key]["adaptive"]
            report(
                dataset=group + " / " + key,
                n=len(rows),
                accuracy=value["accuracy"],
                changed=value["changed"],
            )
            if group == "swarm":
                raw = [r for r in rows if "+" in r["file"]]
                scores.setdefault("stamped", {})[key] = metrics(raw)
    if fingerprint(base) != meta["base"] or any(
        fingerprint(net) != meta["selected"][arm]["hash"] for arm, net in models.items()
    ):
        raise ValueError("Adaptive replay altered saved parameters")
    passed = all(
        s["long"]["metrics_passed"]
        and s["long"]["adaptive"]["correct"]
        >= max(
            s["short"]["adaptive"]["correct"],
            s["long"]["control"]["correct"],
            249 if k == "euroc" else 0,
        )
        for k, s in scores.items()
    )
    result = dict(
        **meta,
        scores=scores,
        metrics_passed=passed,
        independent=False,
        deployed=False,
        replay_identical=True,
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
