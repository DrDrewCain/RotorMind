"""Test long-lag retrieval without changing a forecast time or refitting on evaluation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .feedback_trial import paired
from .inertial_stream import collect
from .kios_field import cohort
from .maneuver_memory import History, SPEC
from .motion_experts import qualifies
from .periodic_trial import POLICY, load_files
from .recorded_words import digest
from .train_flight import directions
from .transition_trial import record
from .turn_trial import save
from .util_trial import intervals, subset


def replay(
    h: Tensor, segments: list[str], controls: list[tuple[int, int]], span: int
) -> list[dict]:
    if h.shape != (len(segments), 21, 3):
        raise ValueError("One second of history required")
    seen = set()
    prev = ""
    rows = []
    for velocity, key, (fixed, adaptive) in zip(h.numpy(), segments, controls, strict=True):
        if key != prev:
            if not key or key in seen:
                raise ValueError("Interleaved segments")
            seen.add(key)
            prev = key
            state = History(span)
            t = 0
        elif not key:
            raise ValueError("Missing segment")
        result = state.issue(t, velocity, fixed, adaptive)
        rows.append(
            dict(
                file=key,
                t=t,
                feedback=t - 1 if t else None,
                fixed=result.fixed,
                adaptive=result.adaptive,
                vote=result.vote._asdict() if result.vote else None,
                wins=result.wins,
                losses=result.losses,
            )
        )
        t += 1
    return rows


def evaluate(
    name: str, h: Tensor, y: Tensor, keys: list[str], prior: Path, sha: str, out: Path
) -> dict:
    if digest(prior) != sha:
        raise ValueError("Changed baseline")
    original = list(map(json.loads, prior.read_bytes().splitlines()))
    controls = [(r["fixed"], r["adaptive"]) for r in original]
    baseline = subset(original)
    result: dict = dict(prior=baseline, priorTrace=sha)
    traces = {}
    for label, span in (("short", 20), ("long", 360)):
        rows = replay(h, keys, controls, span)
        cut = max(1, len(keys) // 2)
        if rows[:cut] != replay(h[:cut], keys[:cut], controls[:cut], span):
            raise ValueError("Noncausal retrieval")
        for i, (row, src, now, actual) in enumerate(
            zip(rows, original, directions(h[:, -1]).tolist(), directions(y).tolist(), strict=True)
        ):
            row.update(now=now, actual=actual)
            if any(row[k] != src[k] for k in ("file", "t", "feedback", "actual", "now")):
                raise ValueError("Changed observations or labels")
            if row["t"] and not torch.equal(h[i, -1], y[i - 1]):
                raise ValueError("Feedback out of alignment")
            if row["vote"] and not 20 <= row["vote"]["delay"] <= min(
                span * 10, (row["t"] + 1) * 10
            ):
                raise ValueError("Out-of-bounds match")
        stats = subset(rows)
        wins = sum(
            a["adaptive"] != a["actual"] == b["adaptive"]
            for a, b in zip(original, rows, strict=True)
        )
        losses = sum(
            a["adaptive"] == a["actual"] != b["adaptive"]
            for a, b in zip(original, rows, strict=True)
        )
        stats.update(
            wins=wins,
            losses=losses,
            matches=sum(bool(r["vote"]) for r in rows),
            beyond20=sum(bool(r["vote"] and r["vote"]["delay"] > 200) for r in rows),
            updates=len(rows) - len(set(keys)),
            paired=paired(original, rows),
            intervals=intervals(rows) if name in ("euroc", "kios") else None,
        )
        result[label] = record(name, label, out, stats, rows, None)
        traces[label] = rows
    result["paired"] = paired(traces["short"], traces["long"])

    def passes(mode: str) -> bool:
        a = result["long"][mode]
        raw = baseline[mode]
        if name == "kios" and (
            a["n"] < 3000
            or a["changed"]["n"] < 300
            or a["climbs"] < 30
            or len({k.split("/")[0] for k in keys}) != 20
            or len({r["actual"] for r in original}) != 7
            or result["long"]["intervals"][mode][0] < 0.9
        ):
            return False
        return bool(
            a["climbs"] > 0
            and qualifies(raw)
            and qualifies(a)
            and a["correct"]
            >= max(
                raw["correct"],
                a["steady"]["n"],
                result["short"][mode]["correct"],
                result["long"]["fixed"]["correct"],
                249 if name == "euroc" else 0,
            )
        )

    result["passed"] = all(passes(mode) for mode in ("fixed", "adaptive"))
    return result


def run(root: Path, balanced: Path, cycle: Path, periodic: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    cfg = json.loads(SPEC.read_bytes())
    for label, folder in (("balance", balanced), ("cycle", cycle), ("periodic", periodic)):
        if digest(folder / "results.json") != cfg[label]:
            raise ValueError("Unknown study")
    base = json.loads((balanced / "results.json").read_bytes())
    previous = json.loads((cycle / "results.json").read_bytes())["results"]
    records, audit = load_files(root, json.loads(POLICY.read_bytes()))
    if audit != json.loads((periodic / "results.json").read_bytes())["manifest"]:
        raise ValueError("Changed UnCal flights")
    results = {}
    for name, parts in records.items():
        histories = []
        targets = []
        keys = []
        for key, (_, w) in parts.items():
            h, _, y = w
            histories.append(h[:, 21:])
            targets.append(y[:, -1])
            keys.extend([key] * len(h))
        results[name] = evaluate(
            name,
            torch.cat(histories),
            torch.cat(targets),
            keys,
            cycle / (name + "-signed.jsonl"),
            previous[name]["signed"]["trace"],
            out,
        )
        save(out, "progress", results)
    groups, _ = collect(root)
    for name in ("euroc", "kios"):
        stream = groups["euroc"] if name == "euroc" else cohort(root)[0]
        series = stream.data.series
        results[name] = evaluate(
            name,
            series[:, :21, :3],
            series[:, -1, :3],
            stream.flights,
            balanced / (name + "-balanced.jsonl"),
            base["results"][name]["balanced"]["trace"],
            out,
        )
        save(out, "progress", results)
    if digest(SPEC) != policy:
        raise ValueError("Changed policy")
    save(
        out,
        "results",
        dict(
            results=results,
            policy=policy,
            checkpoints=base["checkpoints"],
            passed=all(score["passed"] for score in results.values()),
            deployed=False,
            independent=False,
            retrospective=True,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "balanced", "cycle", "periodic", "out"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    run(args.root, args.balanced, args.cycle, args.periodic, args.out)
