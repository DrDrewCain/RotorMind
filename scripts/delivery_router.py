"""Score matched context readouts with delayed feedback and independent flight resets."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import Iterator

import torch

from .delivery_flight import ARCHIVE, breakdown
from .online_direction import Router
from .recorded_words import digest


def replay(joint: list[dict], control: list[dict]) -> Iterator[dict]:
    if not joint or len(joint) != len(control):
        raise ValueError("Incomplete comparison")
    router = Router(weights=torch.tensor([0.4, 0.25, 0.2, 0.15]), rate=1.25, share=0.01)
    for step, (a, b) in enumerate(zip(joint, control, strict=True)):
        if (
            a["t"] != step
            or a["file"] != joint[0]["file"]
            or any(a[k] != b[k] for k in ("t", "file", "now", "prior"))
        ):
            raise ValueError("Mismatched sources or unaligned clocks")
        repeat = [float(k == a["now"]) for k in range(7)]
        experts = torch.tensor([a["probabilities"], b["probabilities"], a["prior"], repeat])
        before = router.weights.tolist()
        choice = router.issue(experts)
        if a["actual"] != b["actual"] or not isinstance(a["actual"], int):
            raise ValueError("Mismatched targets")
        router.resolve(a["actual"])
        yield dict(
            file=a["file"],
            t=step,
            now=a["now"],
            actual=a["actual"],
            jepa=a["jepa"],
            fixed=a["fixed"],
            control=b["fixed"],
            adaptive=choice,
            before=before,
            after=router.weights.tolist(),
        )


def run(joint: Path, control: Path, out: Path) -> None:
    torch.set_num_threads(1)
    if digest(joint / "sources.json") != digest(control / "sources.json"):
        raise ValueError("Recording split differs between arms")
    for p in (joint, control):
        r = json.loads((p / "results.json").read_bytes())
        if r["extra"] != (p == joint) or not r["context"] or r["source"] != ARCHIVE:
            raise ValueError("Expected paired context arms")
    out.mkdir(exist_ok=False)
    results = {}
    total = 0
    print(json.dumps(dict(epoch=0, train=0, validation=3)), flush=True)
    for i, name in enumerate(("delivery", "euroc", "zurich"), 1):
        key = name + ".jsonl"
        logs = [
            [json.loads(line) for line in (p / key).read_text().splitlines()]
            for p in (joint, control)
        ]
        if any(
            len(rows) != json.loads((joint / "results.json").read_bytes())[name]["fixed"]["n"]
            for rows in logs
        ):
            raise ValueError("Missing predictions")
        events = []
        seen = set()
        with (out / key).open("x") as f:
            for label, rows in groupby(zip(*logs, strict=True), key=lambda x: x[0]["file"]):
                if label in seen:
                    raise ValueError("Repeated segment")
                seen.add(label)
                paired = list(rows)
                for event in replay([x[0] for x in paired], [x[1] for x in paired]):
                    f.write(json.dumps(event) + "\n")
                    events.append(event)
                f.flush()
        results[name] = breakdown(events)
        total += len(events)
        info = results[name]["adaptive"]
        print(
            json.dumps(
                dict(epoch=i, epochs=3, one_second=info["accuracy"], macro=info["macroRecall"])
            ),
            flush=True,
        )
    (out / "results.json").write_text(
        json.dumps(dict(scores=results, updates=total, deployed=False), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("joint", "control", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.joint, args.control, args.out)
