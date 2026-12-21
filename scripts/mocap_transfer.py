"""Forecast, reveal and learn from the five earlier indoor flights, then test.

The capture source and coordinate conventions match mocap_replay. April 13 is
excluded because some routes repeat on April 14. No online tuning on either
evaluation set. Output is a research candidate, never the serving checkpoint.
"""

from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from src.world.jepa import ema_update, frozen_copy
from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import (
    Batch,
    MotionJEPA,
    assess,
    load_shadow,
    objective,
    observation,
    stack_examples,
)
from .mocap_replay import streams, tracks
from .recorded_eval import TEST, TRAIN
from .train_flight import directions
from .world_adapter import fingerprint

STREAM_HASH = "ed5ae202e6c4e6613a11404202e10a695f3a1980146b873b1566f0c5b42d50ff"


def training_logs(
    folder: Path, hashes: dict[str, str]
) -> tuple[list[tuple[str, int, Tensor]], dict[str, str]]:
    paths = sorted(folder.glob("test*_bbg.csv"))
    blobs = [p.read_bytes() for p in paths]
    digests = [sha256(b) for b in blobs]
    if len(paths) != 5 or sha256(b"".join(h.digest() for h in digests)).hexdigest() != STREAM_HASH:
        raise ValueError("Expected the five original April 12 motion capture logs")
    new = {f"apr12/{p.name}": h.hexdigest() for p, h in zip(paths, digests, strict=True)}
    if set(new) & set(hashes) or set(new.values()) & set(hashes.values()):
        raise ValueError("Already learned these flights")
    segments = []
    last = 0.0
    for path, blob in zip(paths, blobs, strict=True):
        d = np.loadtxt(blob.splitlines(), skiprows=1, delimiter=",", usecols=(14, 2, 3, 4, 9))
        if not last < d[0, 0] < d[-1, 0]:
            raise ValueError("Non-chronological training input")
        last = d[-1, 0]
        for i, chunk in enumerate(tracks(d)):
            segments.append((path.stem, i, chunk))
    return segments, new


def learn_segment(
    net: MotionJEPA,
    baseline: torch.nn.Module,
    teacher: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    anchors: Batch,
    rows: Tensor,
    weight: float,
    centered: bool,
) -> Iterator[dict]:
    """Predict t+1 first. A gradient step can only affect later predictions."""
    recent: deque[Batch] = deque(maxlen=20)
    for t in range(1, len(rows) - 1):
        first = fingerprint(net)
        x = observation(rows[t - 1], rows[t])
        with torch.no_grad():
            original = int(baseline(x[None]).argmax())
            predicted = int(net(x[None]).argmax())
            previous = int(directions(x[:1]))
        y = observation(rows[t], rows[t + 1])
        actual = int(directions(y[:1]))
        recent.append((x, y))
        if t % 4 == 0 or t == len(rows) - 2:
            ids = torch.randperm(len(anchors[0]))[:20]
            a, b = [
                torch.cat((torch.stack([item[j] for item in recent]), anchors[j][ids]))
                for j in range(2)
            ]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net, teacher, a, b, weight, centered)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            ema_update(teacher, net.encoder, 0.99)
        yield dict(
            t=t,
            predicted=predicted,
            original=original,
            previous=previous,
            actual=actual,
            before=first,
            after=fingerprint(net),
        )


def compare(euroc: Path, model: Path, earlier: Path, later: Path, out: Path) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(193)
    pack = torch.load(model, map_location="cpu", weights_only=True)
    net = load_shadow(model, euroc).requires_grad_(True)
    teacher = frozen_copy(net.encoder).eval()
    teacher.load_state_dict(pack["teacher"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.02)
    frozen = frozen_copy(net).eval()
    if not isinstance(frozen, MotionJEPA):
        raise TypeError("Expected the unchanged motion predictor")
    original_teacher = frozen_copy(teacher)
    chunks, new = training_logs(earlier, pack["hashes"])
    if any(
        sha256((euroc / (name + ".csv")).read_bytes()).hexdigest() != pack["hashes"][name]
        for name in TRAIN
    ):
        raise ValueError("Modified rehearsal flight")
    anchors = stack_examples(recorded(euroc, TRAIN, 200))
    total = sum(len(chunk) - 2 for _, _, chunk in chunks)
    history: list[dict] = []

    def scores(key: str) -> dict:
        return summary(
            *(torch.tensor([item[k] for item in history]) for k in ("actual", "previous", key))
        )

    changes = 0
    out.mkdir(exist_ok=False)
    print(json.dumps(dict(epoch=0, train=total, validation=total)), flush=True)
    with (out / "events.jsonl").open("x") as log:
        for file, part, chunk in chunks:
            for row in learn_segment(
                net, frozen, teacher, optimizer, anchors, chunk, pack["weight"], pack["centered"]
            ):
                history.append(row)
                print(json.dumps(dict(source=file, part=part, **row)), file=log, flush=True)
                if row["before"] != row["after"]:
                    changes += 1
                    stat = scores("predicted")
                    print(
                        json.dumps(
                            dict(
                                epoch=len(history),
                                epochs=total,
                                one_second=stat["accuracy"],
                                macro=stat["macroRecall"],
                            )
                        ),
                        flush=True,
                    )
    report = dict(
        online=scores("predicted"),
        baseline=scores("original"),
        updates=changes,
        original_hash=fingerprint(frozen),
        new_hash=fingerprint(net),
    )
    torch.save(
        {
            **pack,
            "hashes": {**pack["hashes"], **new},
            "model": net.state_dict(),
            "teacher": teacher.state_dict(),
        },
        out / "candidate.pt",
    )
    pairs = dict(
        euroc=stack_examples(recorded(euroc, TEST, 200)),
        april14=stack_examples(x for _, segments in streams(later) for x in segments),
    )
    for key, pair in pairs.items():
        comparison = dict(
            original=assess(frozen, original_teacher, pair),
            candidate=assess(net, teacher, pair),
        )
        q = comparison["candidate"]
        changed = q["changed"]
        passed = (
            changed["n"] > 0
            and min(q["accuracy"], q["macroRecall"], changed["correct"] / changed["n"]) >= 0.9
        )
        report[key] = dict(**comparison, passed=passed)
    if fingerprint(net) != report["new_hash"] or len(history) != total:
        raise ValueError("Unexpected evaluation mutation or incomplete stream")
    with (out / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("euroc", "model", "earlier", "later", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.euroc, args.model, args.earlier, args.later, args.out)
