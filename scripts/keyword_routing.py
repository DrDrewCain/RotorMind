"""Causal comparison of two trained keyword experts on recorded inspection commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .flight_recall import report
from .inspection_trial import intent, measure
from .keyword_alignment import SPEC
from .recorded_words import digest

POLICY = SPEC.with_name("keyword-routing-policy.json")


def route(kernel: list[int], aligned: list[int], feedback: list[int]) -> list[int]:
    """Choose an expert per proposed action, updating losses only after acting."""
    loss = [[0] * 11 for _ in range(2)]
    result = []
    for a, b, y in zip(kernel, aligned, feedback, strict=True):
        if not (0 <= a < 11 and 0 <= b < 11 and 0 <= y <= 2):
            raise ValueError("Unexpected command index")
        choice = 0
        if a == b:
            choice = a
        elif not (a and b):
            k = a or b
            if loss[0][k] < loss[1][k]:
                choice = a
            elif loss[1][k] < loss[0][k]:
                choice = b
        result.append(choice)
        for costs, pred in zip(loss, (a, b), strict=True):
            if pred != y:
                if pred:
                    costs[pred] += 4
                if y:
                    costs[y] += 1
    return result


def scores(rows: list[dict]) -> dict:
    return {
        key: measure([r["word"] for r in rows], [r[key] for r in rows])
        for key in ("fixed", "memory", "aligned", "agreement", "routed")
    }


def gate(m: dict) -> bool:
    return bool(
        m["fixed"]["passed"]
        and m["routed"]["passed"]
        and m["routed"]["correct"] >= max(m[k]["correct"] for k in ("aligned", "memory", "fixed"))
    )


def run(root: Path, out: Path) -> None:
    source = root / "alignment-01"
    meta = json.loads((source / "results.json").read_bytes())
    old = root / "memory-01/events.jsonl"
    trace = source / "events.jsonl"
    if (
        digest(trace) != meta["trace"]
        or digest(old) != meta["comparison"]
        or meta["policy"] != digest(SPEC)
    ):
        raise ValueError("Unmatched prediction or protocol")
    rows = list(map(json.loads, trace.read_bytes().splitlines()))
    previous = list(map(json.loads, old.read_bytes().splitlines()))
    if (
        len(rows) != 1421
        or len({r["sha"] for r in rows}) != len(rows)
        or [{k: v for k, v in r.items() if k != "aligned"} for r in rows] != previous
    ):
        raise ValueError("The input decisions differ")
    out.mkdir(exist_ok=False)
    by_speaker = {}
    for speaker in (6, 7, 8):
        clips = [r for r in rows if r["speaker"] == speaker]
        if [r["updates"] for r in clips] != list(range(len(clips))):
            raise ValueError("Wrong feedback order")
        a = [e["memory"] for e in clips]
        b = [e["aligned"] for e in clips]
        y = [intent(e["word"]) for e in clips]
        routed = route(a, b, y)
        if routed != route(a, b, y):
            raise ValueError("Changed predictions on repeat")
        for row, p in zip(clips, routed, strict=True):
            row.update(agreement=row["aligned"] if row["memory"] == row["aligned"] else 0, routed=p)
        m = scores(clips)
        if m["aligned"] != meta["by_speaker"][str(speaker)]:
            raise ValueError("Changed speaker comparison")
        by_speaker[speaker] = m
        report(speaker=speaker, fixed=m["aligned"], adaptive=m["routed"])
    total = scores(rows)
    report(speaker="all", fixed=total["aligned"], adaptive=total["routed"])
    path = out / "events.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = dict(
        policy=digest(POLICY),
        comparison=digest(trace),
        trace=digest(path),
        scores=total,
        by_speaker=by_speaker,
        subset_passed=gate(total) and all(gate(m) for m in by_speaker.values()),
        independent=False,
        full_speech_passed=False,
        deployed=False,
    )
    tmp = out / "results.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
