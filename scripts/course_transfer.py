"""Keep TII test flights fixed and exclude all training flights on their course."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

from .dynamics_trial import Bank, Dynamics, start
from .flight_dynamics import velocity_metrics
from .flight_recall import report
from .motion_experts import qualifies
from .recorded_words import digest
from .tii_dynamics import COURSES, collect
from .train_flight import directions
from .trajectory_memory import PLAN, LATENT, check_clock, load_inputs, profile, replay
from .turn_trial import save

POLICY = PLAN.with_name("course-transfer.json")


def folds(train: list[str], test: list[str]) -> Iterator[tuple[str, Tensor, Tensor]]:
    if set(train) & set(test) or any(k.split("-")[-1] not in COURSES for k in train + test):
        raise ValueError("Invalid course split")
    for course in COURSES:
        fit = [i for i, k in enumerate(train) if not k.endswith("-" + course)]
        query = [i for i, k in enumerate(test) if k.endswith("-" + course)]
        if len({train[i] for i in fit}) != 8 or len({test[i] for i in query}) != 2:
            raise ValueError("Missing held-out course")
        yield course, torch.tensor(fit), torch.tensor(query)


@torch.no_grad()
def compare(net: Dynamics, train: Bank, b: Bank, trace: list[dict]) -> dict:
    x, z = start(net, train), start(net, b)
    now = b.series[:, 20, :3]
    y = b.series[:, -1, :3]
    fixed, adaptive = torch.empty_like(now), torch.empty_like(now)
    per_course = {}
    for name, fit, query in folds(train.flights, b.flights):
        h = torch.cat([train.series[fit, :21], b.series[query, :21]])
        n = len(fit)
        _, features = profile(h, torch.cat([x[fit], z[query]]), n)
        files = [b.flights[i] for i in query]
        args = (features[:n], train.series[fit, -1, :3], features[n:], now[query], y[query], files)
        fixed[query], adaptive[query] = replay(*args)
        a, c = replay(*args)
        if not torch.equal(a, fixed[query]) or not torch.equal(c, adaptive[query]):
            raise ValueError("Course replay mismatch")
        per_course[name] = dict(
            training=n,
            fixed=velocity_metrics(now[query], y[query], a),
            adaptive=velocity_metrics(now[query], y[query], c),
        )
    scores = {}
    for label, pred in [("fixed", fixed), ("adaptive", adaptive)]:
        scores[label] = velocity_metrics(now, y, pred)
        for row, v, d in zip(trace, pred, directions(pred), strict=True):
            row[label] = dict(direction=int(d), velocity=v.tolist())
    passed = all(s["climbs"] > 0 and qualifies(s) for s in scores.values())
    return dict(scores=scores, courses=per_course, passed=passed)


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    net, known = load_inputs(root)
    results = {}
    for name, total in (("autonomous", 180), ("piloted", 468)):
        train, _, b, _ = collect(root, known, name)
        trace = check_clock(root, name, b)
        if len(trace) != total:
            raise ValueError("Changed evaluation support")
        row = compare(net, train, b, trace)
        path = out / (name + ".jsonl")
        with path.open("x") as stream:
            for item in trace:
                print(json.dumps(item, allow_nan=False), file=stream)
        results[name] = dict(**row, trace=digest(path))
        s = row["scores"]["adaptive"]
        report(dataset=name, n=total, accuracy=s["accuracy"], changed=s["changed"])
    save(
        out,
        "results",
        dict(
            results=results,
            policy=digest(POLICY),
            estimator=digest(PLAN),
            encoder=LATENT,
            independent=False,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
