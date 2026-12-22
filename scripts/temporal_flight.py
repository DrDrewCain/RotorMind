"""Compare one- and twenty-second telemetry histories with real-only JEPA features.

Requires XGBoost, the climb_transfer checkpoint and DronePropA (Ismail et al.,
doi:10.17632/ftdyxrr3c5.1, CC BY 4.0). Recordings with propeller defects are
for stress testing only. Exposure to a new condition is not proof of hardware safety.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from .climb_transfer import assess, pairs
from .dronepropa import check_overlap, corpus, measured, read
from .flight_jepa import MotionJEPA, load_shadow
from .flight_recall import HZ, report
from .freestyle_replay import CHECKPOINT
from .recall_logs import held, training
from .recorded_words import digest
from .train_flight import directions
from .world_adapter import fingerprint

ROUNDS = 80
DATASET = "23ee2b3ebed1df07e550f9fc4fc6360a6a30e04448654483def8325b82568e06"
Batch = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


def stress(folder: Path, reference: list[Tensor]) -> tuple[dict[str, Tensor], dict]:
    files = sorted({p.stem for p in folder.glob("F[123]*") if p.suffix in (".mat", ".npy")})
    if len(files) != 90:
        raise ValueError("Expected all 90 propeller trials")
    tracks = {}
    hashes = {}
    measurements = set()
    manifest = {}
    for name in files:
        a = read(folder, name)
        hashes[name] = sha256(a.tobytes()).hexdigest()
        measurements.add(sha256(a[:, 1:].tobytes()).hexdigest())
        tracks[name], manifest[name] = measured(a)
    if (
        len(measurements) != 90
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != DATASET
    ):
        raise ValueError("Repeated or changed fault data")
    check_overlap(reference, list(tracks.values()))
    return tracks, dict(hashes=hashes, logs=manifest)


@torch.no_grad()
def features(net: MotionJEPA, b: Tensor, stride: int) -> Batch:
    x, y = pairs(b, stride)
    _, future, out = net.forecast(x)
    p, v = b[:, :3], b[:, 3:]
    t = torch.arange(HZ, len(b) - HZ, stride)
    ordinary = [future, out, x.flatten(1)]
    for lag in (1, 3, 6, 10, 15, 20):
        ordinary.extend([v[t - lag], p[t] - p[t - lag]])
    basic = torch.cat(ordinary, 1)
    history = []
    labels = directions(v)
    for seconds in (2, 5, 10, 20):
        width = seconds * HZ
        # Padding with first observation cannot read past the decision.
        past = (t[:, None] - torch.arange(0, width, 5)).clamp_min(0)
        h = v[past]
        rel = p[past] - p[t, None]
        history.extend(
            [
                h.mean(1),
                h.std(1, correction=0),
                h.amax(1),
                h.amin(1),
                rel.amax(1),
                rel.amin(1),
                rel[:, -1],
            ]
        )
        states = labels[past]
        for j in range(7):
            active = states == j
            history.append(active.float().mean(1, keepdim=True))
            if seconds == 20:
                distance = torch.where(active, torch.arange(0, width, 5), width).amin(
                    1, keepdim=True
                )
                history.append(distance.float() / HZ)
    return (
        basic,
        torch.cat(history, 1),
        directions(x[:, 0]),
        directions(y[:, 0]),
        out[:, :7].argmax(1),
    )


def join(items: list[Batch]) -> Batch:
    a, b, c, d, e = zip(*items, strict=True)
    return torch.cat(a), torch.cat(b), torch.cat(c), torch.cat(d), torch.cat(e)


def matrix(batch: Batch, long: bool) -> np.ndarray:
    a, b, *_ = batch
    return (torch.cat([a, b], 1) if long else a).numpy()


def weights(items: list[Batch]) -> np.ndarray:
    parts = []
    for item in items:
        labels = item[3]
        counts = torch.bincount(labels, minlength=7)
        w = (len(labels) / (7 * counts[labels])).sqrt().clamp_max(3.0)
        parts.append(w / w.sum())
    all_weights = torch.cat(parts)
    return (all_weights / all_weights.mean()).numpy()


def train(groups: list[Batch], dev: Batch, long: bool, path: Path) -> None:
    import xgboost as xgb

    full = join(groups)
    train_data = xgb.DMatrix(
        matrix(full, long), label=full[3].numpy(), weight=weights(groups), nthread=1
    )
    validation = xgb.DMatrix(matrix(dev, long), nthread=1)
    params = dict(
        objective="multi:softprob",
        num_class=7,
        eta=0.08,
        max_depth=6,
        max_bin=128,
        tree_method="hist",
        subsample=0.85,
        seed=2801,
        nthread=1,
    )
    report(epoch=0, long=long, train=len(full[3]), validation=len(dev[3]))
    model = xgb.Booster(params, [train_data, validation])
    for i in range(ROUNDS):
        model.update(train_data, i)
        if i == 0 or (i + 1) % 4 == 0:
            pred = torch.from_numpy(model.predict(validation)).argmax(1)
            from .diagnose_recorded import summary

            m = summary(dev[3], dev[2], pred)
            report(
                epoch=i + 1,
                epochs=ROUNDS,
                long=long,
                one_second=m["accuracy"],
                macro=m["macroRecall"],
                changes=m["changed"]["correct"] / m["changed"]["n"],
            )
    model.save_model(path)
    report(selected=ROUNDS, long=long)


def delayed(scores: Tensor, targets: Tensor, *, lag: int = 1) -> Tensor:
    """Allow each label to update the model only once its measurement is available."""
    if (
        lag not in (1, 2)
        or targets.ndim != 1
        or targets.dtype != torch.long
        or len(targets) == 0
        or ((targets < 0) | (targets >= 7)).any()
        or scores.shape != (len(targets), 7)
        or not scores.isfinite().all()
    ):
        raise ValueError("Missing logits, invalid targets or feedback lag")
    bias = scores.new_zeros(7)
    predictions: list[Tensor] = []
    for i, s in enumerate(scores):
        j = i - lag
        if j >= 0:
            bias = 0.96 * bias - 0.3 * predictions[j]
            bias[targets[j]] += 0.3
            bias.clamp_(-1.5, 1.5)
        predictions.append((s + bias).softmax(0))
    return torch.stack(predictions)


def decisions(key: str, logits: list[Tensor], batch: Batch, *, lag: int = 1) -> list[dict]:
    a, b = logits
    _, _, now, y, jepa = batch
    one, two = delayed(a, y, lag=lag), delayed(b, y, lag=lag)
    return [
        dict(
            t=i,
            file=key,
            now=int(now[i]),
            actual=int(y[i]),
            jepa=int(jepa[i]),
            control=int(a[i].argmax()),
            control_online=int(one[i].argmax()),
            fixed=int(b[i].argmax()),
            adaptive=int(two[i].argmax()),
            probabilities=two[i].tolist(),
        )
        for i in range(len(y))
    ]


def evaluate(net: MotionJEPA, sets: dict[str, dict[str, Tensor]], out: Path) -> dict:
    import xgboost as xgb

    models = []
    for key in ("short", "long"):
        model = xgb.Booster(params={"nthread": 1})
        model.load_model(out / (key + ".ubj"))
        model.set_param("nthread", "1")
        models.append(model)
    results = {}
    for name, group in sets.items():
        events: list[dict] = []
        for file, b in group.items():
            sample = features(net, b, HZ)
            logits = [
                torch.from_numpy(m.inplace_predict(matrix(sample, bool(j)), predict_type="margin"))
                for j, m in enumerate(models)
            ]
            r = decisions(file, logits, sample)
            if r != decisions(file, logits, sample):
                raise ValueError("Non-repeatable predictions")
            events.extend(r)
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(e, allow_nan=False) + "\n" for e in events)
        )
        results[name] = assess(events)
        a = results[name]["adaptive"]
        report(
            dataset=name,
            n=a["n"],
            accuracy=a["accuracy"],
            changed=a["changed"],
            climb=[a["climbsCorrect"], a["climbs"]],
        )
        if name == "faults":
            for f in ("F1", "F2", "F3"):
                results[f] = assess([e for e in events if e["file"].startswith(f + "_")])
    return results


def run(root: Path, parent: Path, out: Path) -> None:
    torch.set_num_threads(1)
    if digest(parent) != CHECKPOINT:
        raise ValueError("Unexpected original signature")
    model = load_shadow(parent, root / "euroc")
    known = torch.load(parent, weights_only=True, map_location="cpu")["hashes"]
    climb = root / "climb-01"
    checkpoint = torch.load(climb / "models.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["candidate"])
    if fingerprint(model) != checkpoint["signatures"][2]:
        raise ValueError("Changed climb readout")
    out.mkdir(exist_ok=False)
    folder = root / "external/dronepropa"
    d1, test, manifest = corpus(folder)
    meta = json.loads((climb / "sources.json").read_bytes())
    if meta["dronepropa"] != manifest or meta["original"] != known:
        raise ValueError("Different original splits")
    inputs, val = training(root, known)
    inputs.append(list(d1.values()))
    groups = [join([features(model, b, 1) for b in g]) for g in inputs]
    dev = join([features(model, b, HZ) for b in val])
    train(groups, dev, False, out / "short.ubj")
    train(groups, dev, True, out / "long.ubj")
    sets, source = held(root, known)
    sets["dronepropa"] = test
    sets["faults"], source["faults"] = stress(folder, list(d1.values()) + list(test.values()))
    source["healthy"] = manifest
    (out / "sources.json").write_text(json.dumps(source, indent=2))
    hashes = {k: digest(out / (k + ".ubj")) for k in ("short", "long")}
    scores = evaluate(model, sets, out)
    if fingerprint(model) != checkpoint["signatures"][2] or any(
        v != digest(out / (k + ".ubj")) for k, v in hashes.items()
    ):
        raise ValueError("Fixed model changed")
    result = dict(
        scores=scores,
        models=hashes,
        parent=fingerprint(model),
        repeat_identical=True,
        deployed=False,
        passed=all(m["metrics_passed"] for m in scores.values())
        and scores["faults"]["enough_support"],
    )
    (out / "results.tmp").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
