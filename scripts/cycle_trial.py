"""Replay a bounded causal recurrence expert alongside existing flight decisions."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import torch
from torch import Tensor

from .chain_data import sources
from .cycle_memory import Cycle
from .diagnose_recorded import summary
from .feedback_trial import paired
from .flight_recall import report
from .motion_experts import SOURCES, qualifies
from .periodic_trial import POLICY, load_files
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import load_inputs
from .transition_trial import splits
from .turn_trial import save
from .util_field import cohort

SPEC = POLICY.with_name("cycle-memory.json")
MODES = ("fixed", "adaptive")


def replay(
    history: Tensor, keys: list[str], controls: list[tuple[int, int]], signed: bool
) -> list[dict]:
    if history.shape != (len(keys), 21, 3):
        raise ValueError("Pass only the measured prefix")
    model = Cycle(signed)
    seen = set()
    previous = ""
    results = []
    for h, k, (fixed, adaptive) in zip(history.numpy(), keys, controls, strict=True):
        if not k:
            raise ValueError("Empty segment")
        if k != previous:
            if k in seen:
                raise ValueError("Interleaved recording")
            seen.add(k)
            previous = k
            model = Cycle(signed)
        v = model.issue(h, fixed, adaptive)
        results.append(dict(t=model.t - 1, file=k, **v._asdict()))
    return results


def assess(
    name: str, h: Tensor, keys: list[str], y: Tensor, trace: Path, expected: str, out: Path
) -> dict:
    if digest(trace) != expected:
        raise ValueError("Modified baseline")
    ref = list(map(json.loads, trace.read_bytes().splitlines()))
    controls = [(r["fixed"], r["adaptive"]) for r in ref]
    now = directions(h[:, -1])
    if not torch.isfinite(y).all() or y.shape != (len(keys), 3):
        raise ValueError("Missing endpoints")
    actual = directions(y)
    for i, (k, r) in enumerate(zip(keys, ref, strict=True)):
        if (r["file"], r["now"], r["actual"]) != (k, int(now[i]), int(actual[i])):
            raise ValueError("Inconsistent labels or recording")
        if r["t"] and (not i or keys[i - 1] != k or not torch.equal(y[i - 1], h[i, -1])):
            raise ValueError("Misaligned outcome")
    scores = {}
    rows = {}

    def stats(a: list[dict]) -> dict:
        out = {}
        for mode in MODES:
            pred = torch.tensor([v[mode] for v in a])
            m = summary(actual, now, pred)
            for key, mask in [
                ("new", (now != 3) & (actual == 3)),
                ("ongoing", (now == 3) & (actual == 3)),
            ]:
                m[key] = dict(n=int(mask.sum()), correct=int((pred[mask] == 3).sum()))
            out[mode] = m
        return out

    scores["prior"] = stats(ref)
    for arm in ("repeat", "signed"):
        signed = arm == "signed"
        seq = replay(h, keys, controls, signed)
        cut = max(1, len(seq) // 2)
        if seq != replay(h, keys, controls, signed) or seq[:cut] != replay(
            h[:cut], keys[:cut], controls[:cut], signed
        ):
            raise ValueError("Replay changed with stream length")
        for r, base in zip(seq, ref, strict=True):
            if any(r[k] != base[k] for k in ("file", "t", "feedback")):
                raise ValueError("Changed stream clock")
            r.update(actual=base["actual"], now=base["now"])
        path = out / f"{name}-{arm}.jsonl"
        path.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in seq))
        m = stats(seq)
        scores[arm] = dict(
            **m,
            trace=digest(path),
            matches=sum(r["match"] is not None for r in seq),
            paired=paired(ref, seq),
            updates=len(seq) - len(set(keys)),
        )
        rows[arm] = seq
        a = m["adaptive"]
        report(dataset=name + " / " + arm, n=len(seq), accuracy=a["accuracy"], changed=a["changed"])
    persistence = int((now == actual).sum())
    ok = True
    for mode in MODES:
        a = scores["signed"][mode]
        minimum = max(
            persistence,
            scores["prior"][mode]["correct"],
            scores["repeat"][mode]["correct"],
            {"euroc": 249, "vertical": 51}.get(name, 0),
        )
        if a["climbs"] <= 0 or not qualifies(a) or a["correct"] < minimum:
            ok = False
    return dict(
        **scores,
        priorTrace=expected,
        persistence=persistence,
        passed=ok,
        difference=paired(rows["repeat"], rows["signed"]),
    )


def run(root: Path, chain: Path, phase: Path, out: Path) -> None:
    torch.set_num_threads(2)
    spec = json.loads(SPEC.read_bytes())
    if (
        digest(chain / "results.json") != spec["chain"]
        or digest(phase / "results.json") != spec["phase"]
    ):
        raise ValueError("Unexpected baseline")
    base = json.loads((chain / "results.json").read_bytes())
    earlier = json.loads((phase / "results.json").read_bytes())
    out.mkdir(exist_ok=False)
    records, audit = load_files(root, json.loads(POLICY.read_bytes()))
    if audit != earlier["manifest"]:
        raise ValueError("Motion capture cohort changed")
    results = {}
    for name, segments in records.items():
        histories = []
        targets = []
        keys = []
        for key, (_, w) in segments.items():
            h, _, y = w
            histories.append(h[:, 21:])
            targets.append(y[:, -1])
            keys.extend([key] * len(h))
        results[name] = assess(
            name,
            torch.cat(histories),
            keys,
            torch.cat(targets),
            phase / f"{name}-online.jsonl",
            earlier["scores"][name]["online"]["trace"],
            out,
        )
        save(out, "progress", results)
    _, known = load_inputs(root)
    train, dev, test = splits(root, known)
    field, review = cohort(root / "external/util-field/poses", train + dev + test)
    if review != json.loads((root / "util08-01/audit.json").read_bytes()):
        raise ValueError("UTIL recordings changed")
    _, melon, phantom, receipt = sources(root / "external", train + dev + test + [field])
    if digest(chain / "audit.json") != base["audit"] or json.loads(
        json.dumps(receipt)
    ) != json.loads((chain / "audit.json").read_bytes()):
        raise ValueError("Transfer cohort changed")
    for name, b in zip(
        (*SOURCES, "melon", "phantom", "util"), test + [melon, phantom, field], strict=True
    ):
        results[name] = assess(
            name,
            b.series[:, :21, :3],
            b.flights,
            b.series[:, -1, :3],
            chain / f"{name}-expanded.jsonl",
            base["results"][name]["expanded"]["trace"],
            out,
        )
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(
            policy=digest(SPEC),
            results=results,
            passed=all(x["passed"] for x in results.values()),
            independent=False,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "chain", "phase", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.chain, args.phase, args.out)
