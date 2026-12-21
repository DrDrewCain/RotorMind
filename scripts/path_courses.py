"""Measure learned path memory with both TII controllers held out by course."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .course_transfer import folds
from .diagnose_recorded import summary
from .dynamics_trial import Bank, data
from .feedback_trial import paired
from .flight_recall import report
from .motion_experts import SOURCES, score
from .path_history import POLICY, batch, inputs, passes, train_pair
from .recorded_words import digest
from .tii_dynamics import COURSES, collect
from .trajectory_memory import LATENT, check_clock, load_inputs
from .turn_trial import save

PLAN = POLICY.with_name("path-courses.json")
ARMS = ("control", "history")


def partition(train: Bank, test: Bank, course: str) -> tuple[Bank, Bank]:
    def subset(b: Bank, idx: Tensor) -> Bank:
        return Bank(b.series[idx], b.command[idx], [b.flights[j] for j in idx.tolist()])

    splits = {name: (i, j) for name, i, j in folds(train.flights, test.flights)}
    i, j = splits[course]
    return subset(train, i), subset(test, j)


def combine(rows: list[dict]) -> dict:
    values = {k: torch.tensor([v[k] for v in rows]) for k in ("actual", "now", "fixed", "adaptive")}
    return {k: summary(values["actual"], values["now"], values[k]) for k in ("fixed", "adaptive")}


def run(root: Path, reference: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    original = json.loads((reference / "results.json").read_bytes())
    if original["policy"] != digest(POLICY) or original["encoder"] != LATENT:
        raise ValueError("Unexpected familiar-course replay")
    net, known = load_inputs(root)
    base, dev, _ = data(root)
    common = [batch(base[0], net, 1), batch(base[1], net, 20)]
    validation = [batch(b, net, 20) for b in dev]
    tracks = {}
    for name in SOURCES[2:]:
        t, _, test, _ = collect(root, known, name)
        check_clock(root, name, test)
        tracks[name] = (t, test)
    rows: dict[str, dict[str, list[dict]]] = {k: {a: [] for a in ARMS} for k in tracks}
    studies = {}
    for course in COURSES:
        folder = out / course
        folder.mkdir()
        parts = {k: partition(t, b, course) for k, (t, b) in tracks.items()}
        training = common + [batch(t, net, 1) for t, _ in parts.values()]
        models, meta = train_pair(training, validation, folder, course + " / ")
        statistics: dict[str, dict] = {}
        for key, (train, test) in parts.items():
            features = batch(test, net, 20)
            scores = {}
            for label, model in models.items():
                x = inputs(features, label)
                m, r = score(model, test, x)
                if (m, r) != score(model, test, x):
                    raise ValueError("Course replay is unstable")
                scores[label] = combine(r)
                rows[key][label].extend(r)
            statistics[key] = dict(
                train=sorted(set(train.flights)), test=sorted(set(test.flights)), scores=scores
            )
            a = scores["history"]["adaptive"]
            report(dataset=course + " / " + key, n=a["n"], accuracy=a["accuracy"], changed=a["changed"])
        studies[course] = dict(checkpoints=meta, groups=statistics)
        save(out, "progress", studies)
    results = {}
    for name, arms in rows.items():
        scores = {}
        for label, events in arms.items():
            events.sort(key=lambda r: (r["file"], r["t"]))
            past = reference / f"{name}-{label}.jsonl"
            if digest(past) != original["results"][name][label]["trace"]:
                raise ValueError("Edited original predictions")
            before = [json.loads(line) for line in past.read_text().splitlines()]
            path = out / past.name
            path.write_text("".join(json.dumps(r) + "\n" for r in events))
            scores[label] = dict(
                **combine(events), trace=digest(path), vs_familiar=paired(before, events)
            )
        old = original["results"][name]["history"]
        ok = passes(scores, name) and all(
            scores["history"][k]["correct"] >= old[k]["correct"] for k in ("fixed", "adaptive")
        )
        results[name] = dict(**scores, paired=paired(arms["control"], arms["history"]), passed=ok)
    save(
        out,
        "results",
        dict(
            policy=digest(PLAN),
            encoder=LATENT,
            parent=digest(reference / "results.json"),
            courses=studies,
            results=results,
            independent=False,
            deployed=False,
            passed=all(m["passed"] for m in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.reference, args.out)
