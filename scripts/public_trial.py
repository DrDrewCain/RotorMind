"""Matched flight continuation with and without new aircraft and JEPA updates."""

from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import NamedTuple

import torch

from .context_replay import locked
from .context_climb import compare_streams
from .context_trial import examples, fit, progress
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context
from .flight_dynamics import velocity_metrics
from .flight_update import segments
from .motion_experts import qualifies
from .public_flight import PLAN, selection, cohort
from .recorded_words import digest
from .trajectory_memory import check_clock, load_inputs
from .transition_trial import splits
from .turn_trial import save
from .world_adapter import fingerprint

RULES = ("repeat", "diverse", "joint")


class Study(NamedTuple):
    models: dict[str, tuple[Dynamics, Context]]
    banks: dict[str, Bank]
    info: dict


def train(root: Path, source: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Verifying training sources")
    parent = locked(source)["attention"]
    ref = fingerprint(parent)
    if ref != json.loads(PLAN.read_bytes())["parent"]:
        raise ValueError("Unexpected parent")
    folder = root / "external/px4open23"
    plan = selection(folder)
    encoder, known = load_inputs(root)
    training, dev, test = splits(root, known)
    original = fingerprint(encoder)
    groups = [examples(b, encoder, k) for b, k in zip(training, [20, 1, 20, 20], strict=True)]
    new, audit = cohort(folder, plan, "train", training + dev + test)
    fresh = examples(new, encoder, 1)
    save(out, "train", audit)
    info: dict = dict(
        policy=digest(PLAN),
        parent=ref,
        initial=original,
        initialEncoder=fingerprint(encoder.encoder),
        training=digest(out / "train.json"),
        windows=len(fresh.x),
        clips=len(fresh.clips),
        models={},
    )
    for rule in RULES:
        dest = out / rule
        dest.mkdir()
        progress(out, stage="Training", rule=rule)
        joint = deepcopy(encoder).train().requires_grad_(True) if rule == "joint" else None
        series = [b.series for b in training + [new]] if joint is not None else None
        group = groups[1] if rule == "repeat" else fresh
        model = fit(
            groups + [group],
            "attention",
            dest,
            parent=parent,
            joint=joint,
            series=series,
            frozen_encoder=info["initialEncoder"],
        )
        net = encoder if joint is None else joint
        torch.save(net.state_dict(), dest / "dynamics.pt")
        info["models"][rule] = dict(
            hash=fingerprint(model),
            file=digest(dest / "attention.pt"),
            dynamics=fingerprint(net),
            encoder=fingerprint(net.encoder),
            weights=digest(dest / "dynamics.pt"),
        )
        if (
            (fingerprint(net.encoder) != info["initialEncoder"]) != (rule == "joint")
            or fingerprint(parent) != ref
            or fingerprint(encoder) != original
        ):
            raise ValueError("Unexpected training updates")
    save(out, "lock", info)
    progress(out, stage="Weights locked")


def prepare(root: Path, out: Path, *, reuse: bool = False) -> Study:
    info = json.loads((out / "lock.json").read_bytes())
    if (
        info["policy"] != digest(PLAN)
        or info["training"] != digest(out / "train.json")
        or info["parent"] != json.loads(PLAN.read_bytes())["parent"]
    ):
        raise ValueError("Changed experiment")
    models = {}
    for rule in RULES:
        dest = out / rule
        pin = info["models"][rule]
        encoder = Dynamics().eval().requires_grad_(False)
        model = Context().eval().requires_grad_(False)
        for module, path, key, ref in (
            (model, dest / "attention.pt", "file", "hash"),
            (encoder, dest / "dynamics.pt", "weights", "dynamics"),
        ):
            if digest(path) != pin[key]:
                raise ValueError("Changed weights")
            module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            if fingerprint(module) != pin[ref]:
                raise ValueError("Mismatched weights")
        if (
            fingerprint(encoder.encoder) != pin["encoder"]
            or (pin["encoder"] != info["initialEncoder"]) != (rule == "joint")
            or (pin["dynamics"] != info["initial"]) != (rule == "joint")
        ):
            raise ValueError("Unmatched encoder")
        models[rule] = (encoder, model)
    if not reuse:
        progress(out, stage="Checking transfer")
    folder = root / "external/px4open23"
    plan = selection(folder)
    original, known = load_inputs(root)
    if (
        fingerprint(original) != info["initial"]
        or fingerprint(original.encoder) != info["initialEncoder"]
    ):
        raise ValueError("Initial model changed")
    training, dev, test = splits(root, known)
    check_clock(root, "euroc", test[0])
    if len(dev[0].flights) != 200:
        raise ValueError("Development clock changed")
    others = training + dev + test
    new, audit = cohort(folder, plan, "train", others)
    if audit != json.loads((out / "train.json").read_bytes()):
        raise ValueError("Changed training data")
    transfer, files = cohort(folder, plan, "transfer", others + [new])
    if reuse:
        if files != json.loads((out / "transfer.json").read_bytes()):
            raise ValueError("Changed evaluation data")
    else:
        save(out, "transfer", files)
    return Study(models, dict(euroc=test[0], development=dev[0], transfer=transfer), info)


def passes(scores: dict, name: str, vehicles: int) -> bool:
    if set(scores) != set(RULES) or name not in {"euroc", "development", "transfer"}:
        return False
    for mode in ("fixed", "adaptive"):
        m = scores["joint"][mode]
        if (
            not qualifies(m)
            or len(m["confusion"]) != 7
            or any(not sum(row) for row in m["confusion"])
            or m["predictedClimbs"] <= 0
            or m["climbsCorrect"] < 0.9 * m["predictedClimbs"]
            or m["correct"]
            < max(
                m["steady"]["n"],
                scores["repeat"][mode]["correct"],
                scores["diverse"][mode]["correct"],
                scores["joint"]["fixed"]["correct"],
                249 if name == "euroc" else 0,
            )
        ):
            return False
        if name == "transfer" and (
            vehicles < 10
            or m["n"] < 500
            or m["changed"]["n"] < 100
            or m["climbs"] < 30
            or not scores["joint"]["intervals"][mode][0] >= 0.9
        ):
            return False
    return True


def climb_breakdown(rows: list[dict]) -> dict:
    """Split upward-dominant endpoints by direction at issue, without inferring intent."""
    scores: dict = {}
    for mode in ("fixed", "adaptive"):
        scores[mode] = {}
        for label, ongoing in (("start", False), ("ongoing", True)):
            group = [r for r in rows if (r["now"] == 3) == ongoing]
            scores[mode][label] = dict(
                n=sum(r["actual"] == 3 for r in group),
                correct=sum(r[mode] == 3 and r["actual"] == 3 for r in group),
                falseAlarms=sum(r[mode] == 3 and r["actual"] != 3 for r in group),
            )
    return scores


def audit_climbs(out: Path) -> None:
    results = json.loads((out / "results.json").read_bytes())
    scores = results["progress"]["scores"]
    report: dict = {}
    for name in ("euroc", "development", "transfer"):
        report[name] = {}
        for rule in RULES + ("edges",):
            if rule not in scores[name]:
                continue
            pin = scores[name][rule]
            path = out / rule / (name + "-attention.jsonl")
            if digest(path) != pin["trace"]:
                raise ValueError("Changed flight trace")
            parts = climb_breakdown([json.loads(line) for line in path.read_bytes().splitlines()])
            for mode, by_type in parts.items():
                m = pin[mode]
                expected = dict(
                    n=m["climbs"],
                    correct=m["climbsCorrect"],
                    falseAlarms=m["predictedClimbs"] - m["climbsCorrect"],
                )
                for key, value in expected.items():
                    if sum(item[key] for item in by_type.values()) != value:
                        raise ValueError("Inconsistent climb counts")
            report[name][rule] = parts
    save(out, "climbs", report)


def check_history(b: Bank) -> None:
    for i, j in segments(b.flights):
        if not torch.equal(b.series[i : j - 1, 20:], b.series[i + 1 : j, :21]):
            raise ValueError("Broken one-second clock")


def vector_report(b: Bank, predicted: torch.Tensor) -> list[dict]:
    """Secondary dynamics diagnostic only. No horizon selection for the direction gate."""
    if predicted.shape != (len(b.flights), 4, 3) or not torch.isfinite(predicted).all():
        raise ValueError("Invalid trajectory prediction")
    return [
        dict(
            ms=ms,
            **velocity_metrics(b.series[:, 20, :3], b.series[:, 25 + 5 * i, :3], predicted[:, i]),
        )
        for i, ms in enumerate((250, 500, 750, 1000))
    ]


@torch.inference_mode()
def replay(out: Path, study: Study, realtime: bool) -> None:
    models, banks, info = study
    for b in banks.values():
        check_history(b)
    data = compare_streams(out, models, banks, realtime)
    for rule, (enc, m) in models.items():
        pin = info["models"][rule]
        if fingerprint(enc) != pin["dynamics"] or fingerprint(m) != pin["hash"]:
            raise ValueError("Weights changed in replay")
    vehicles = len({f.split("/")[0] for f in banks["transfer"].flights})
    checks = {k: passes(item, k, vehicles) for k, item in data["scores"].items()}
    # After the direction run has finished, compare the two distinct dynamics models.
    diagnostics = {
        k: {
            rule: vector_report(b, models[rule][0](b.series[:, :21].clone()))
            for rule in ("diverse", "joint")
        }
        for k, b in banks.items()
    }
    save(out, "velocity", diagnostics)
    state = dict(stage="Complete", **data)
    save(
        out,
        "results",
        dict(
            progress=state,
            velocity=digest(out / "velocity.json"),
            checks=checks,
            vehicles=vehicles,
            weights=info,
            transfer=digest(out / "transfer.json"),
            retrospective=True,
            deployed=False,
        ),
    )
    save(out, "progress", state)
    audit_climbs(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-from", type=Path)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train_from is not None:
        train(args.root, args.train_from, args.out)
    else:
        replay(args.out, prepare(args.root, args.out), args.realtime)
