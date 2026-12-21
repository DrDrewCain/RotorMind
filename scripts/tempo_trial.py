"""Matched test of speed variation on the original shortest flights."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
from typing import Iterator

import torch
from torch import Tensor
from .feedback_trial import paired
from .flight_tempo import Tempo
from .inertial_stream import collect
from .maneuver_memory import SPEC as MEMORY
from .motion_experts import qualifies
from .periodic_trial import POLICY, load_files
from .recorded_words import digest
from .train_flight import directions
from .transition_trial import record
from .turn_trial import save
from .util_trial import subset

SPEC = MEMORY.with_name("flight-tempo.json")


def groups(root: Path) -> Iterator[tuple[str, list[str], Tensor, Tensor]]:
    uncal, _ = load_files(root, json.loads(POLICY.read_bytes()))
    for name, parts in uncal.items():
        histories = []
        targets = []
        keys = []
        for key, (_, (h, _, y)) in parts.items():
            histories.append(h[:, 21:])
            targets.append(y[:, -1])
            keys.extend([key] * len(h))
        yield name, keys, torch.cat(histories), torch.cat(targets)
    g = collect(root)[0]["euroc"]
    yield "euroc", g.flights, g.data.series[:, :21, :3], g.data.series[:, -1, :3]


def replay(h: Tensor, controls: list[tuple[str, int, int, bool]], variable: bool) -> list[dict]:
    rows = []
    seen = set()
    prev = ""
    for v, (key, fixed, adaptive, occupied) in zip(h.numpy(), controls, strict=True):
        if not key:
            raise ValueError("Empty identifier")
        if key != prev:
            if key in seen:
                raise ValueError("Interrupted segment")
            prev = key
            seen.add(key)
            model = Tempo(variable)
            t = 0
        a, b, vote = model.issue(t, v, fixed, adaptive, occupied)
        rows.append(
            dict(
                file=key,
                t=t,
                feedback=t - 1 if t else None,
                fixed=a,
                adaptive=b,
                proposal=vote._asdict() if vote else None,
            )
        )
        t += 1
    return rows


def evaluate(
    name: str, keys: list[str], h: Tensor, y: Tensor, prior: list[dict], out: Path
) -> dict:
    m: dict = dict(previous=subset(prior))
    controls = [
        (key, r["fixed"], r["adaptive"], r["vote"] is not None)
        for key, r in zip(keys, prior, strict=True)
    ]
    for arm in ("rigid", "variable"):
        variable = arm == "variable"
        rows = replay(h, controls, variable)
        cut = len(rows) // 2
        if rows[:cut] != replay(h[:cut], controls[:cut], variable):
            raise ValueError("Future input changed forecasts")
        for i, (a, b, now, truth) in enumerate(
            zip(rows, prior, directions(h[:, -1]).tolist(), directions(y).tolist(), strict=True)
        ):
            a.update(actual=truth, now=now)
            if any(a[k] != b[k] for k in ("file", "t", "feedback", "actual", "now")) or (
                a["t"] and not torch.equal(y[i - 1], h[i, -1])
            ):
                raise ValueError("Mismatch with locked observations")
            p = a["proposal"]
            if p and (
                b["vote"]
                or p["delay"] - p["speed"] <= 20
                or p["delay"] + 2 * p["speed"] > (a["t"] + 1) * 10
            ):
                raise ValueError("Unconfirmed continuation")
        stats = subset(rows)
        stats.update(
            matches=sum(bool(r["proposal"]) for r in rows),
            rescaled=sum(bool(r["proposal"] and r["proposal"]["speed"] != 10) for r in rows),
            paired=paired(prior, rows),
        )
        m[arm] = record(name, arm, out, stats, rows, None)
    m["passed"] = all(
        m[k][mode]["climbs"] > 0
        and qualifies(m[k][mode])
        and m["variable"][mode]["correct"]
        >= max(
            m[k][mode]["correct"],
            m[k][mode]["steady"]["n"],
            m["variable"]["fixed"]["correct"],
            249 if name == "euroc" else 0,
        )
        for k in ("previous", "rigid", "variable")
        for mode in ("fixed", "adaptive")
    )
    return m


def run(root: Path, reference: Path, out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    lock = json.loads(SPEC.read_bytes())["reference"]
    if lock != digest(reference / "results.json"):
        raise ValueError("Unknown reference")
    original = json.loads((reference / "results.json").read_bytes())
    results = {}
    for name, keys, h, y in groups(root):
        path = reference / (name + "-long.jsonl")
        if digest(path) != original["results"][name]["long"]["trace"]:
            raise ValueError("Unverified decisions")
        prior = list(map(json.loads, path.read_bytes().splitlines()))
        results[name] = evaluate(name, keys, h, y, prior, out)
    if len(results) != 5 or digest(SPEC) != policy:
        raise ValueError("Incomplete test")
    save(
        out,
        "results",
        dict(
            results=results,
            passed=all(x["passed"] for x in results.values()),
            policy=policy,
            reference=lock,
            retrospective=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reference", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.reference, args.out)
