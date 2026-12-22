"""Guard adaptive decisions using observed outcomes of prior disagreements only."""

from __future__ import annotations
import argparse
from collections import deque
import json
from pathlib import Path

import torch
from .diagnose_recorded import summary
from .flight_recall import report
from .mixture_trial import SPEC, ARMS
from .motion_experts import SOURCES, qualifies
from .recorded_words import digest
from .turn_trial import save

POLICY = SPEC.with_name("correction-gate.json")
LOCK = "bca2f831624f9398f0aebb7f8ec3989213f93aaa1b316632359c91967de04cf6"


class Gate:
    def __init__(self) -> None:
        self.pending: tuple[int, int] | None = None
        self.wins: deque[int] = deque(maxlen=32)

    def choose(self, now: int, fixed: int, adaptive: int) -> int:
        if not all(type(k) is int and 0 <= k < 7 for k in (now, fixed, adaptive)):
            raise ValueError("Invalid direction")
        if self.pending is not None:
            old, new = self.pending
            self.wins.append(int(new == now) - int(old == now))
        self.pending = (fixed, adaptive) if fixed != adaptive else None
        return adaptive if sum(self.wins) >= 2 else fixed


def replay(rows: list[dict]) -> tuple[dict, list[dict]]:
    traces = []
    seen: set[str] = set()
    gate = Gate()
    for i, row in enumerate(rows):
        key = row["file"]
        t = row["t"]
        if t == 0:
            if key in seen:
                raise ValueError("Repeated session")
            seen.add(key)
            gate = Gate()
        elif not i or rows[i - 1]["file"] != key or rows[i - 1]["t"] + 1 != t:
            raise ValueError("Broken clock")
        if row["feedback"] != (t - 1 if t else None):
            raise ValueError("Unconfirmed feedback")
        chosen = gate.choose(row["now"], row["fixed"], row["adaptive"])
        traces.append(dict(file=key, t=t, chosen=chosen, advantage=sum(gate.wins)))
    if not rows or any(b["t"] and a["actual"] != b["now"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Invalid feedback")
    y = torch.tensor([r["actual"] for r in rows])
    now = torch.tensor([r["now"] for r in rows])
    fixed = torch.tensor([r["fixed"] for r in rows])
    scores = {}
    for name, p in (
        ("adaptive", torch.tensor([r["adaptive"] for r in rows])),
        ("chosen", torch.tensor([r["chosen"] for r in traces])),
    ):
        scores[name] = dict(
            **summary(y, now, p),
            gained=int(((p == y) & (fixed != y)).sum()),
            lost=int(((p != y) & (fixed == y)).sum()),
            switched=int((fixed != p).sum()),
        )
    return dict(fixed=summary(y, now, fixed), **scores), traces


def run(folder: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    source = folder / "results.json"
    study = json.loads(source.read_bytes())
    if (
        digest(folder / "checkpoints.json") != LOCK
        or study["policy"] != digest(SPEC)
        or study["checkpoints"] != json.loads((folder / "checkpoints.json").read_bytes())
    ):
        raise ValueError("Changed mixture study")
    results = {}
    for name in (*SOURCES, "util"):
        group = study["results"][name]
        scores = {}
        for arm in ARMS:
            src = folder / f"{name}-{arm}.jsonl"
            if digest(src) != group[arm]["trace"]:
                raise ValueError("Changed input trace")
            rows = list(map(json.loads, src.read_bytes().splitlines()))
            m, trace = replay(rows)
            if (m, trace) != replay(rows):
                raise ValueError("Nonrepeatable gate")
            for mode in ("fixed", "adaptive"):
                if any(m[mode][k] != v for k, v in group[arm][mode].items()):
                    raise ValueError("Mismatched source metrics")
            path = out / src.name
            path.write_text("".join(json.dumps(r) + "\n" for r in trace))
            scores[arm] = dict(**m, trace=digest(path))
            report(
                dataset=name + " / " + arm,
                n=len(rows),
                accuracy=m["chosen"]["accuracy"],
                changed=m["chosen"]["changed"],
            )
        a = scores["heading"]
        m = a["chosen"]
        passed = (
            group["passed"]
            and m["climbs"] > 0
            and qualifies(m)
            and m["correct"] >= max(a[k]["correct"] for k in ("fixed", "adaptive"))
        )
        results[name] = dict(**scores, passed=passed)
    save(
        out,
        "results",
        dict(
            results=results,
            policy=digest(POLICY),
            source=digest(source),
            independent=False,
            deployed=False,
            passed=all(x["passed"] for x in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
