"""Paired causal trial with the unchanged one-second motion benchmarks."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from .axis_extension import anchored
from .axis_flight import AxisForecast, windows
from .feedback_flight import ARMS, RATE, Batch, FeedbackReadout, build, fit, infer, merge
from .flight_recall import report
from .px4_trial import audit, clock, verify_windows
from .recorded_words import digest
from .sequence_flight import adapt, context
from .sequence_trial import load_trajectories, metrics, references
from .swarm_field import MODELS, restore
from .temporal_flight import decisions
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/feedback-policy.json"


def regular(track: Tensor, base: AxisForecast, delay: int = 0) -> Batch:
    return build(windows(track, 1, delay)[::5], base)


def native(folder: Path, keys: dict[str, np.ndarray], base: AxisForecast) -> dict[str, Batch]:
    data = {}
    for name, anchors in keys.items():
        with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as f:
            v, t, _ = clock(f["velocity_timestamp_us"], f["velocity_value"], anchors)
        ticks = torch.arange(int(t[0]), int(t[-1]) + 1, 50)
        if not torch.equal(ticks[::RATE], t):
            raise ValueError("Changed PX4 clock")
        data[name] = build(anchored(v, ticks), base)
    return data


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    policy = digest(POLICY)
    folder = root / "external/px4forecast"
    splits = audit(folder)
    verify_windows(root, splits)
    banks, dev, _ = load_trajectories(root)
    base = restore(root)["natural"]
    groups = [merge([regular(t, base, int(i == 4)) for t in bank]) for i, bank in enumerate(banks)]
    groups.append(merge(list(native(folder, splits["train"], base).values())))
    valid = [
        [regular(t, base) for t in dev],
        list(native(folder, splits["validation"], base).values()),
    ]
    counts = [sum(len(t.velocity[::RATE]) for t in g) for g in valid]
    if counts != [200, 4940]:
        raise ValueError("Changed development set")
    selection = {}
    for arm in ARMS:
        model, epoch = fit(groups, valid, arm)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        selection[arm] = dict(epoch=epoch, sha=digest(path), hash=fingerprint(model))
    if fingerprint(base) != MODELS["natural"] or digest(POLICY) != policy:
        raise ValueError("Base or policy changed during training")
    save(
        out,
        "selection",
        dict(
            selected=selection,
            windows=[len(g[1]) for g in groups],
            development=counts,
            base=MODELS["natural"],
            parameters=sum(p.numel() for p in model.parameters()),
            policy=policy,
        ),
    )


def restore_arms(out: Path, meta: dict) -> dict[str, FeedbackReadout]:
    if meta["policy"] != digest(POLICY) or meta["base"] != MODELS["natural"]:
        raise ValueError("Policy or base changed after fitting")
    models = {}
    for arm in ARMS:
        path = out / (arm + ".pt")
        spec = meta["selected"][arm]
        if digest(path) != spec["sha"]:
            raise ValueError("Changed weights")
        model = FeedbackReadout(arm == "feedback").eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(model) != spec["hash"]:
            raise ValueError("Wrong readout")
        models[arm] = model
    return models


@torch.no_grad()
def predict(name: str, batch: Batch, net: FeedbackReadout, lag: int) -> list[dict]:
    logits, state = infer(net, batch)
    v = batch.velocity[::RATE]
    now, y = directions(v), directions(batch.target[::RATE, -1])
    original = batch.prior[::RATE, -1]
    rows = decisions(name, [original, logits], (v, v, now, y, original.argmax(1)), lag=lag)
    probs, count = adapt(logits, context(v, logits, state), y, lag)
    if count != max(len(rows) - lag, 0):
        raise ValueError("Incorrect feedback clock")
    for i, r in enumerate(rows):
        r["bias"] = r["adaptive"]
        r["adaptive"] = int(probs[i].argmax())
        r["probabilities"] = probs[i].tolist()
        r["feedback"] = i - lag if i >= lag else None
    return rows


def paired(motion: list[dict], feedback: list[dict]) -> dict:
    """Resample physical sessions, keeping paired forecasts together."""
    sessions: dict[str, list[int]] = {}
    for a, b in zip(motion, feedback, strict=True):
        if any(a[k] != b[k] for k in ("file", "t", "now", "actual")):
            raise ValueError("Unpaired forecast")
        row = sessions.setdefault(a["file"].split("/")[0], [0, 0])
        row[0] += int(b["actual"] == b["adaptive"]) - int(a["actual"] == a["adaptive"])
        row[1] += 1
    if not sessions:
        raise ValueError("Missing comparisons")
    counts = np.array(list(sessions.values()))
    delta = float(counts[:, 0].sum() / len(motion))
    ci = []
    if len(counts) > 1:
        picks = np.random.default_rng(555).integers(len(counts), size=(5000, len(counts)))
        good, total = counts[picks].sum(axis=1).T
        ci = np.quantile(good / total, [0.025, 0.975]).tolist()
    return dict(delta=delta, interval=ci, sessions=len(counts))


def score_group(
    group: str,
    batches: dict[str, Batch],
    refs: dict[str, list[dict]],
    models: dict[str, FeedbackReadout],
    out: Path,
    *,
    check_control: bool = True,
) -> tuple[dict, dict, bool]:
    if set(refs) != set(batches):
        raise ValueError("Changed recording IDs")
    lag = 2 if group == "pelican" else 1
    scores = {}
    events: dict[str, list[dict]] = {}
    for arm, net in models.items():
        rows = []
        for name, batch in batches.items():
            sequence = predict(name, batch, net, lag)
            if sequence != predict(name, batch, net, lag):
                raise ValueError("Replay not deterministic")
            for r, ref in zip(sequence, refs[name], strict=True):
                if any(r[k] != ref[k] for k in ("file", "t", "now", "actual")):
                    raise ValueError("Original evaluation clock changed")
                if check_control and (
                    r["control"] != ref["fixed"] or r["control_online"] != ref["adaptive"]
                ):
                    raise ValueError("Changed JEPA reference")
            rows.extend(sequence)
        events[arm] = rows
        trace = out / f"{group}-{arm}.jsonl"
        trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        scores[arm] = dict(**metrics(rows), trace=digest(trace))
        m = scores[arm]["adaptive"]
        report(dataset=group + " / " + arm, n=m["n"], accuracy=m["accuracy"], changed=m["changed"])
    f = scores["feedback"]
    passed = f["metrics_passed"] and f["adaptive"]["correct"] >= max(
        f["control"]["correct"],
        scores["motion"]["adaptive"]["correct"],
        249 if group == "euroc" else 0,
    )
    return scores, paired(events["motion"], events["feedback"]), passed


def evaluate(root: Path, out: Path) -> None:
    meta = json.loads((out / "selection.json").read_bytes())
    models = restore_arms(out, meta)
    base = restore(root)["natural"]
    _, _, held = load_trajectories(root)
    folder = root / "external/px4forecast"
    splits = audit(folder)
    scores, comparisons, gates = {}, {}, {}
    for group in [*held, "px4"]:
        if group == "px4":
            batches = native(folder, splits["test"], base)
        else:
            batches = {
                name: regular(track, base, int(group == "pelican"))
                for name, track in held[group].items()
            }
        scores[group], comparisons[group], gates[group] = score_group(
            group, batches, references(root, group), models, out
        )
    if fingerprint(base) != meta["base"] or any(
        fingerprint(net) != meta["selected"][k]["hash"] for k, net in models.items()
    ):
        raise ValueError("Weights changed during replay")
    save(
        out,
        "results",
        dict(
            **meta,
            scores=scores,
            paired=comparisons,
            gates=gates,
            metrics_passed=all(gates.values()),
            independent=False,
            deployed=False,
            replay_identical=True,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=["train", "score", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode != "score":
        train(args.root, args.out)
    if args.mode != "train":
        evaluate(args.root, args.out)


if __name__ == "__main__":
    main()
