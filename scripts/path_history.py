"""Measure the value of a short path reconstructed from past velocity only."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
from pathlib import Path

import torch
from torch import Tensor

from .dynamics_trial import Bank, Dynamics, data
from .feedback_trial import paired
from .flight_recall import report
from .motion_experts import Experts, SOURCES, fit, prepare, qualifies, score
from .recorded_words import digest
from .tii_dynamics import collect
from .trajectory_memory import PLAN, LATENT, check_clock, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

POLICY = PLAN.with_name("path-history.json")
WINDOWS = (2, 4, 8, 16, 32)


def integrated(v: Tensor, stride: int) -> Tensor:
    # Each frame enters once, even with overlapping windows in the training set.
    if not torch.equal(v[1:, : 21 - stride], v[:-1, stride:]):
        raise ValueError("Velocity windows do not share the expected observations")
    h = torch.cat([v[0], v[1:, -stride:].reshape(-1, 3)]).double()
    dp = (h[1:] + h[:-1]) / 40
    path = torch.cat([dp, dp.norm(dim=1, keepdim=True)], 1).cumsum(0)
    path = torch.cat([path.new_zeros(1, 4), path])
    now = torch.arange(20, len(path), stride)
    values = []
    for duration in WINDOWS:
        lag = torch.arange(duration * 20 + 1)
        p = path[(now[:, None] - lag).clamp_min(0)]
        diff = p[:, :, :3] - p[:, :1, :3]
        terms = [p[:, 0] - p[:, -1], diff.amin(1), diff.amax(1)]
        values.append(torch.cat([terms[0][:, :3], terms[1], terms[2], terms[0][:, 3:]], 1) / duration)
    return torch.cat(values, 1).asinh().float()


def history(v: Tensor, flights: list[str], stride: int) -> Tensor:
    if v.shape != (len(flights), 21, 3) or stride not in (1, 20) or not flights or not v.isfinite().all():
        raise ValueError("Only consecutive observed one-second histories are allowed")
    start = 0
    groups: dict[str, Tensor] = {}
    for name, entries in groupby(flights):
        if name in groups:
            raise ValueError("Interleaved flights")
        end = start + len(list(entries))
        groups[name] = integrated(v[start:end], stride)
        start = end
    return torch.cat(list(groups.values()))


def batch(b: Bank, encoder: Dynamics, stride: int) -> tuple[Tensor, ...]:
    x, *tensors = prepare(b, encoder)
    memory = history(b.series[:, :21, :3], b.flights, stride)
    return torch.cat([x, memory], 1), *tensors


def inputs(parts: tuple[Tensor, ...], arm: str) -> tuple[Tensor, ...]:
    if arm == "history":
        return parts
    if arm != "control":
        raise ValueError("Unknown arm")
    x = parts[0].clone()
    x[:, -50:] = 0
    return x, *parts[1:]


def passes(scores: dict, name: str) -> bool:
    return all(
        m["climbs"] > 0
        and qualifies(m)
        and m["correct"] >= max(scores["control"][arm]["correct"], 249 if name == "euroc" else 0)
        for arm in ("fixed", "adaptive")
        for m in [scores["history"][arm]]
    )


def train_pair(
    training: list[tuple[Tensor, ...]], validation: list[tuple[Tensor, ...]], out: Path, prefix: str = ""
) -> tuple[dict[str, Experts], dict]:
    models = {}
    checkpoints = {}
    for arm in ("control", "history"):
        model = fit(
            [inputs(t, arm) for t in training],
            [inputs(t, arm) for t in validation],
            "latent",
            history_width=50,
            label=prefix + arm,
        )
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        checkpoints[arm] = dict(hash=fingerprint(model), sha=digest(path))
        models[arm] = model
    save(out, "checkpoints", checkpoints)
    return models, checkpoints


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    net, known = load_inputs(root)
    train, dev, test = data(root)
    for label in SOURCES[2:]:
        t, _, b, _ = collect(root, known, label)
        train.append(t)
        test.append(b)
    if [len(v.flights) for v in test] != [448, 3630, 180, 468]:
        raise ValueError("Benchmark lengths changed")
    seen: set[str] = set()
    for split in (train, dev, test):
        ids = {name for bank in split for name in bank.flights}
        if seen & ids:
            raise ValueError("Overlapping splits")
        seen.update(ids)
    training = [batch(t, net, 20 if key == "px4" else 1) for key, t in zip(SOURCES, train, strict=True)]
    validation = [batch(t, net, 20) for t in dev]
    models, checkpoints = train_pair(training, validation, out)
    results = {}
    for name, b in zip(SOURCES, test, strict=True):
        ref = check_clock(root, name, b)
        expected = {(r["file"], r["t"]): r for r in ref}
        parts = batch(b, net, 20)
        scores = {}
        rows = {}
        for label, model in models.items():
            data_in = inputs(parts, label)
            m, r = score(model, b, data_in)
            if (m, r) != score(model, b, data_in) or fingerprint(model) != checkpoints[label]["hash"]:
                raise ValueError("Nonrepeatable replay")
            if len(r) != len(ref) or len({(v["file"], v["t"]) for v in r}) != len(ref):
                raise ValueError("Missing or repeated forecast")
            for v in r:
                original = expected[v["file"], v["t"]]
                if any(original[k] != v[k] for k in original):
                    raise ValueError("Mismatched prediction clock")
            trace = out / f"{name}-{label}.jsonl"
            trace.write_text("".join(json.dumps(v) + "\n" for v in r))
            rows[label] = r
            scores[label] = dict(**m, trace=digest(trace))
            a = m["adaptive"]
            report(dataset=name + " / " + label, n=len(r), accuracy=a["accuracy"], changed=a["changed"])
        results[name] = dict(
            **scores, paired=paired(rows["control"], rows["history"]), passed=passes(scores, name)
        )
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(
            policy=digest(POLICY),
            encoder=LATENT,
            results=results,
            train=[len(b.flights) for b in train],
            checkpoints=checkpoints,
            independent=False,
            deployed=False,
            passed=all(v["passed"] for v in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
