"""Pre-registered retrospective test of bounded spatial history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .context_climb import compare_streams
from .context_trial import progress
from .dynamics_trial import Dynamics
from .flight_context import Context
from .flight_envelope import Envelope, MODES, visited
from .impulse_trial import SPEC as BASE, bank, fit, observed, passes, prepare, restore, training
from .inertial_stream import Stream, collect
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = BASE.with_name("flight-envelope.json")


def history(s: Stream, stride: int) -> torch.Tensor:
    return visited(s.data.series[:, :21], s.flights, stride).flatten(1)


def reference(root: Path) -> tuple[dict, Dynamics, Context]:
    source = root / "impulse24-01"
    spec = json.loads(SPEC.read_bytes())
    if (
        digest(source / "lock.json") != spec["parent"]
        or digest(source / "results.json") != spec["comparison"]
    ):
        raise ValueError("Unknown reference")
    info, models = restore(root, source)
    encoder, parent = models["impulse"]
    return info, encoder, parent


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Aligning measured flight data")
    info, encoder, parent = reference(root)
    streams, receipt = collect(root)
    save(out, "sources", receipt)
    if digest(out / "sources.json") != info["sources"]:
        raise ValueError("Different data")
    sources = []
    for k in ("train", "extra"):
        s = streams[k]
        t = training(s, encoder)
        g = t.group
        sources.append(t._replace(group=g._replace(x=torch.cat([g.x, history(s, 20)], 1))))
    weights: dict = dict(
        policy=digest(SPEC),
        sources=info["sources"],
        encoder=info["encoder"],
        parent=fingerprint(parent),
        arms={},
    )
    for arm in MODES:
        progress(out, stage="Training", rule=arm)
        folder = out / arm
        folder.mkdir()
        net = fit(parent, sources, arm, folder, architecture=Envelope)
        path = folder / "envelope.pt"
        torch.save(net.state_dict(), path)
        weights["arms"][arm] = dict(
            hash=fingerprint(net),
            sha=digest(path),
            parameters=sum(t.numel() for t in net.parameters()),
        )
    save(out, "lock", weights)
    progress(out, stage="Weights locked")


def aligned(path: Path, target: str, baseline: list[dict] | None = None) -> list[dict]:
    if digest(path) != target:
        raise ValueError("Trace changed")
    rows = [json.loads(v) for v in path.read_bytes().splitlines()]
    if baseline is not None:
        for a, b in zip(rows, baseline, strict=True):
            if any(a[k] != b[k] for k in ("file", "t", "now", "actual", "feedback")):
                raise ValueError("Unmatched forecasts")
    return rows


def retained(score: dict, events: dict, other: dict, ref: dict) -> bool:
    for mode in ("fixed", "adaptive"):
        new, old = score[mode], other[mode]
        if (
            new["correct"] < old["correct"]
            or new["changed"]["correct"] < old["changed"]["correct"]
            or new["climbsCorrect"] < old["climbsCorrect"]
            or events[mode]["start"]["correct"] < ref[mode]["start"]["correct"]
        ):
            return False
    return True


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    progress(out, stage="Checking transfer")
    info, encoder, parent = reference(root)
    prior = json.loads((root / "impulse24-01/results.json").read_bytes())
    weights = json.loads((out / "lock.json").read_bytes())
    if (
        weights["policy"] != digest(SPEC)
        or weights["sources"] != info["sources"]
        or weights["parent"] != fingerprint(parent)
        or weights["encoder"] != fingerprint(encoder)
    ):
        raise ValueError("Changed provenance")
    models: dict[str, tuple[Dynamics, Context]] = {}
    for arm in MODES:
        path = out / arm / "envelope.pt"
        if digest(path) != weights["arms"][arm]["sha"]:
            raise ValueError("Changed checkpoint")
        model = Envelope(arm).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(model) != weights["arms"][arm]["hash"]:
            raise ValueError("Incorrect model")
        models[arm] = (encoder, model)
    streams = prepare(root, out, info)
    if digest(out / "transfer.json") != prior["transfer"]:
        raise ValueError("Different transfer data")
    banks = {k: bank(s) for k, s in streams.items()}
    for b in banks.values():
        check_history(b)
    extra = {k: torch.cat([observed(s), history(s, 1)], 1) for k, s in streams.items()}
    data = compare_streams(out, models, banks, realtime, extra=extra)
    if data["total"] != prior["progress"]["total"] or data["n"] != data["total"]:
        raise ValueError("Incomplete replay")
    checks = {}
    climbs: dict = {}
    for k, scores in data["scores"].items():
        old = prior["progress"]["scores"][k]
        name = k + "-attention.jsonl"
        ref = aligned(root / "impulse24-01/impulse" / name, old["impulse"]["trace"])
        climbs[k] = {}
        for arm in MODES:
            rows = aligned(out / arm / name, scores[arm]["trace"], ref)
            climbs[k][arm] = climb_breakdown(rows)
        primary = scores["history"]
        events = climbs[k]["history"]
        checks[k] = (
            passes(k, dict(old, impulse=primary), events, prior["vehicles"])
            and retained(primary, events, scores["blind"], climbs[k]["blind"])
            and retained(primary, events, old["impulse"], prior["climbs"][k]["impulse"])
        )
    if (
        any(fingerprint(net) != weights["arms"][arm]["hash"] for arm, (_, net) in models.items())
        or fingerprint(encoder) != weights["encoder"]
    ):
        raise ValueError("Unexpected update during replay")
    state = dict(stage="Complete", **data)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            climbs=climbs,
            weights=weights,
            transfer=prior["transfer"],
            retrospective=True,
            deployed=False,
        ),
    )
    save(out, "progress", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train:
        train(args.root, args.out)
    else:
        replay(args.root, args.out, args.realtime)
