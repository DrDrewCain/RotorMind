"""After scoring, ask when the logged velocity request matched the final direction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .envelope_trial import aligned
from .flight_intent import goal_errors
from .px4_trial import audit
from .recorded_words import digest
from .train_flight import directions
from .turn_trial import save

AT = ("issue", "250", "500", "750")


def goal_series(t: np.ndarray, v: np.ndarray, anchors: np.ndarray) -> Tensor:
    # The goal at each quarter comes only from that quarter's preceding 250 ms.
    queries = (anchors[:, None] + 250000 * np.arange(4)).ravel()
    ref = goal_errors(t, v, queries, torch.zeros(len(queries), 3))
    complete = ref.isfinite().all(1)
    labels = torch.full((len(ref),), -1, dtype=torch.long)
    labels[complete] = directions(ref[complete])
    return labels.view(-1, 4)


def summarize(records: list[dict], goals: Tensor) -> dict:
    if goals.shape != (len(records), 4) or (goals < -1).any() or (goals > 6).any():
        raise ValueError("Expected four direction labels per forecast")
    groups = {k: dict(n=0, correct=0, starts=0, startsCorrect=0) for k in (*AT, "other", "missing")}
    for row, series in zip(records, goals.tolist(), strict=True):
        y = row["actual"]
        if row["now"] == y:
            continue
        if -1 in series:
            group = "missing"
        else:
            group = AT[series.index(y)] if y in series else "other"
        score = groups[group]
        ok = row["adaptive"] == y
        score["n"] += 1
        score["correct"] += int(ok)
        score["starts"] += int(y == 3)
        score["startsCorrect"] += int(y == 3 and ok)
    return dict(
        n=len(records),
        changes=sum(s["n"] for s in groups.values()),
        climbStarts=sum(s["starts"] for s in groups.values()),
        groups=groups,
    )


def run(root: Path, out: Path) -> None:
    result = out / "results.json"
    state = json.loads(result.read_bytes())["progress"]
    if state["stage"] != "Complete" or state["n"] != state["total"]:
        raise ValueError("Only examine controller logs after scoring")
    folder = root / "external/px4forecast"
    clocks = audit(folder)
    scores = {}
    for split, key in (("px4", "test"), ("calibration", "calibration")):
        m = state["scores"][split]["matched"]
        records = aligned(out / "matched" / (split + "-attention.jsonl"), m["trace"])
        if [(r["file"], r["t"]) for r in records] != [
            (name, i) for name, ts in clocks[key].items() for i in range(len(ts))
        ]:
            raise ValueError("Controller clock mismatch")
        goals = []
        for name, ts in clocks[key].items():
            with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as log:
                goals.append(goal_series(log["setpoint_timestamp_us"], log["setpoint_value"], ts))
        item = summarize(records, torch.cat(goals))
        if (
            item["changes"] != m["adaptive"]["changed"]["n"]
            or sum(g["correct"] for g in item["groups"].values())
            != m["adaptive"]["changed"]["correct"]
        ):
            raise ValueError("Unmatched change counts")
        scores[split] = item
    save(
        out,
        "timing",
        dict(
            posthoc=True,
            source=digest(result),
            splits=scores,
            note="First sampled agreement with the eventual direction on changes. Require complete recent velocity references at issue and 250, 500 and 750 ms later. Missing counts every incomplete series. This post-score association cannot establish when a decision was made or what a model could predict.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.out)
