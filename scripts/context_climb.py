"""Continue a matched pair from the same attention checkpoint and audit vertical recall."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from typing import NamedTuple

import torch

from .context_replay import locked, issue, verify
from .context_trial import SPEC, examples, fit, Group, progress
from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context
from .motion_experts import qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import check_clock, load_inputs
from .transition_trial import splits
from .turn_trial import save
from .util_trial import subset
from .world_adapter import fingerprint

PLAN = SPEC.with_name("context-climb.json")
RULES = {"longer": 1.0, "climb": 6.0}


def training_fit(model: Context, g: Group) -> list[dict]:
    labels = torch.cat(
        [
            model(g.x[i : i + 256], g.route[i : i + 256])[0].argmax(-1)
            for i in range(0, len(g.x), 256)
        ]
    )
    return [summary(g.target[:, i], g.past[:, -1], labels[:, i]) for i in range(4)]


class Study(NamedTuple):
    encoder: Dynamics
    models: dict[str, Context]
    banks: dict[str, Bank]
    info: dict


def train(root: Path, source: Path, out: Path) -> Study:
    out.mkdir(exist_ok=False)
    progress(out, stage="Verifying training sources")
    parent = locked(source)["attention"]
    ref = fingerprint(parent)
    if ref != json.loads(PLAN.read_bytes())["parent"]:
        raise ValueError("Unexpected parent")
    encoder, known = load_inputs(root)
    training, dev, test = splits(root, known)
    groups = [examples(b, encoder, k) for b, k in zip(training, [20, 1, 20, 20], strict=True)]
    info: dict = dict(
        policy=digest(PLAN),
        parent=ref,
        trainingFit={"parent": training_fit(parent, groups[0])},
        models={},
    )
    models = {}
    for key, w in RULES.items():
        folder = out / key
        folder.mkdir()
        progress(out, stage="Training", rule=key)
        model = fit(groups, "attention", folder, parent=parent, climb_weight=w)
        info["models"][key] = dict(
            hash=fingerprint(model), file=digest(folder / "attention.pt"), weight=w
        )
        info["trainingFit"][key] = training_fit(model, groups[0])
        models[key] = model
    if fingerprint(parent) != ref:
        raise ValueError("Parent changed")
    save(out, "lock", info)
    check_clock(root, "euroc", test[0])
    return Study(encoder, models, {"development": dev[0], "euroc": test[0]}, info)


def passes(item: dict, original: bool) -> bool:
    for mode in ("fixed", "adaptive"):
        c = item["climb"][mode]
        if (
            not qualifies(c)
            or any(not sum(row) for row in c["confusion"])
            or c["predictedClimbs"] <= 0
            or c["climbsCorrect"] < 0.9 * c["predictedClimbs"]
            or c["correct"]
            < max(
                c["steady"]["n"],
                item["longer"][mode]["correct"],
                item["climb"]["fixed"]["correct"],
                249 if original else 0,
            )
        ):
            return False
    return True


@torch.inference_mode()
def compare_streams(
    out: Path,
    models: dict[str, tuple[Dynamics, Context]],
    banks: dict[str, Bank],
    realtime: bool,
    *,
    extra: dict[str, torch.Tensor] | None = None,
) -> dict:
    total = sum(len(b.flights) for b in banks.values())
    first = next(iter(models))
    streams = {
        (k, rule): issue(
            Bank(b.series[:, :21], torch.empty(0), b.flights),
            encoder,
            {"attention": model},
            extra=extra[k] if extra is not None else None,
        )
        for k, b in banks.items()
        for rule, (encoder, model) in models.items()
    }
    pending: dict[tuple[str, str], list[dict]] = {}
    rows: dict[tuple[str, str], list[dict]] = {tag: [] for tag in streams}
    tick = 0
    start = time.monotonic()
    while pending or streams:
        if realtime:
            time.sleep(max(0.0, start + tick - time.monotonic()))
        for tag, items in pending.items():
            b = banks[tag[0]]
            for r in items:
                y = int(directions(b.series[r["index"], -1:, :3])[0])
                fixed, adaptive = r["attention"]
                rows[tag].append(dict(**r, actual=y, fixed=fixed, adaptive=adaptive))
        pending = {}
        for tag, stream in list(streams.items()):
            batch = next(stream, [])
            if batch:
                pending[tag] = batch
            else:
                del streams[tag]
        if tick:
            scores = {k: {rule: subset(rows[k, rule]) for rule in models} for k in banks}
            data = dict(
                total=total,
                n=sum(x[first]["fixed"]["n"] for x in scores.values()),
                scores=scores,
                tick=tick,
                seconds=time.monotonic() - start,
                realtime=realtime,
            )
            save(out, "progress", dict(stage="Replaying", **data))
        tick += 1
    for k, b in banks.items():
        for rule, (encoder, model) in models.items():
            verdict = verify(
                k,
                b,
                rows[k, rule],
                {"attention": model},
                encoder,
                out / rule,
                extra=extra[k] if extra is not None else None,
            )
            checked = verdict["arms"]["attention"]
            if any(checked[m] != scores[k][rule][m] for m in ("fixed", "adaptive")):
                raise ValueError("Mismatched live and offline metrics")
            scores[k][rule] = checked
    if data["n"] != total:
        raise ValueError("Incomplete stream")
    return data


def replay(out: Path, study: Study, realtime: bool) -> None:
    encoder, models, banks, info = study
    data = compare_streams(out, {k: (encoder, v) for k, v in models.items()}, banks, realtime)
    scores = data["scores"]
    if any(fingerprint(m) != info["models"][k]["hash"] for k, m in models.items()):
        raise ValueError("Unexpected weight update")
    final = {k: passes(scores[k], k == "euroc") for k in banks}
    if data["n"] != 648:
        raise ValueError("Incomplete replay")
    data["scores"] = scores
    progress(out, stage="Complete", n=data["n"], checks=final)
    save(
        out, "results", dict(**data, checks=final, weights=info, retrospective=True, deployed=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.out, train(args.root, args.source, args.out), args.realtime)
