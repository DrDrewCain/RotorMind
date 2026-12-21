"""Matched spectral controls on a separate, precommitted sample of public airframes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .context_climb import compare_streams
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_context import Context
from .flight_impulse import change_target
from .flight_vibration import MODES, Vibration, features
from .impulse_data import SPEC as PRIOR, fresh, measured
from .impulse_trial import Source, bank, fit, observed, passes, previous_banks, restore, training
from .inertial_stream import Stream, collect
from .public_edges import boundary_group
from .public_flight import selection
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .trajectory_memory import check_clock
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PRIOR.with_name("flight-vibration.json")


def inputs(
    root: Path, out: Path, *, evaluation: bool
) -> tuple[dict[str, Stream], Dynamics, Context]:
    cfg = json.loads(SPEC.read_bytes())
    source = root / "impulse24-01"
    if digest(source / "lock.json") != cfg["parent"]:
        raise ValueError("Unrecognized parent")
    info, models = restore(root, source)
    encoder, parent = models["impulse"]
    folder = root / "external/vibration26"
    catalog = root / "external/px4open23"
    if (
        digest(folder / "selection.json") != cfg["selection"]
        or digest(catalog / "catalog.json") != cfg["catalog"]
    ):
        raise ValueError("Altered sample")
    plan = selection(
        catalog,
        reserve=root / "external/impulse24/selection.json",
        additional=folder / "selection.json",
    )
    streams, meta = collect(root, detailed=True)
    if not evaluation:
        save(out, "sources", meta)
    if digest(out / "sources.json") != info["sources"] or meta != json.loads(
        (out / "sources.json").read_bytes()
    ):
        raise ValueError("Changed base samples")
    check_clock(root, "euroc", bank(streams["euroc"]))
    known = previous_banks(root) + [bank(s) for s in streams.values()]
    previous, ledger = fresh(root, known)
    if ledger != json.loads((source / "transfer.json").read_bytes()):
        raise ValueError("Previous cohort mismatch")
    known.append(bank(previous))
    train, records = measured(folder, plan, "train", known, count=24, detailed=True)
    if not evaluation:
        save(out, "train", records)
        return dict(train=streams["train"], extra=streams["extra"], px4=train), encoder, parent
    if json.loads((out / "train.json").read_bytes()) != records:
        raise ValueError("Changed training logs")
    transfer, records = measured(
        folder, plan, "transfer", known + [bank(train)], count=44, detailed=True
    )
    save(out, "transfer", records)
    return (
        dict(
            euroc=streams["euroc"],
            development=streams["dev"],
            manual=streams["manual"],
            pattern=streams["pattern"],
            transfer=transfer,
        ),
        encoder,
        parent,
    )


def separate(s: Stream) -> tuple[Stream, Tensor]:
    raw = s.data.sensor
    spectrum = torch.cat([features(chunk) for chunk in raw.split(512)])
    return Stream(s.data._replace(sensor=raw[:, :, :12].contiguous()), s.flights), spectrum


def source(s: Stream, encoder: Dynamics, packed: bool) -> Source:
    base, frequency = separate(s)
    if packed:
        b = bank(base)
        g = boundary_group(b, encoder)
        g = g._replace(x=torch.cat([g.x, observed(base)], 1))
        targets = change_target(b.series)
    else:
        g, targets = training(base, encoder)
    return Source(g._replace(x=torch.cat([g.x, frequency], 1)), targets)


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    data, encoder, parent = inputs(root, out, evaluation=False)
    sources = [source(data[key], encoder, key == "px4") for key in ("train", "extra", "px4")]
    weights: dict = dict(
        policy=digest(SPEC),
        sources=digest(out / "sources.json"),
        train=digest(out / "train.json"),
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
        windows=[len(s.delta) for s in sources],
        arms={},
    )
    sample = None
    for arm in MODES:
        folder = out / arm
        folder.mkdir()
        progress(out, stage="Training", rule=arm)
        counts = torch.zeros(len(data["px4"].flights), dtype=torch.long)
        model = fit(parent, sources, arm, folder, architecture=Vibration, exposure=counts)
        if (sample is not None and not torch.equal(sample, counts)) or int(counts.sum()) != 83200:
            raise ValueError("Sampling mismatch")
        sample = counts
        target = folder / "vibration.pt"
        torch.save(model.state_dict(), target)
        weights["arms"][arm] = dict(
            sha=digest(target),
            hash=fingerprint(model),
            parameters=sum(p.numel() for p in model.parameters()),
        )
    assert sample is not None
    mask = sample > 0
    flights = data["px4"].flights
    weights["sample"] = dict(
        unique=int(mask.sum()),
        presentations=int(sample.sum()),
        vehicles=len(
            {k.split("/")[0] for k, seen in zip(flights, mask.tolist(), strict=True) if seen}
        ),
        counts=torch.bincount(sources[-1].group.target[mask, -1], minlength=7).tolist(),
    )
    save(out, "lock", weights)
    progress(out, stage="Weights locked")


def load_heads(out: Path, weights: dict) -> dict[str, Context]:
    if (
        weights["policy"] != digest(SPEC)
        or weights["sources"] != digest(out / "sources.json")
        or weights["train"] != digest(out / "train.json")
        or set(weights["arms"]) != set(MODES)
    ):
        raise ValueError("Invalid trial lock")
    models: dict[str, Context] = {}
    for arm in MODES:
        path = out / arm / "vibration.pt"
        lock = weights["arms"][arm]
        if digest(path) != lock["sha"]:
            raise ValueError("Altered checkpoint")
        model = Vibration(arm).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(model) != lock["hash"]:
            raise ValueError("Unexpected trained weights")
        models[arm] = model
    return models


def assess(
    out: Path, scores: dict, vehicles: int, previous: dict, source_dir: Path
) -> tuple[dict, dict]:
    checks = {}
    climbs: dict = {}
    for name, arms in scores.items():
        if set(arms) != set(MODES):
            raise ValueError("Missing trial arm")
        filename = name + "-attention.jsonl"
        reference = None
        if name != "transfer":
            ref = previous["progress"]["scores"][name]["impulse"]
            reference = aligned(source_dir / "impulse" / filename, ref["trace"])
        climbs[name] = {}
        for arm in MODES:
            trace = aligned(out / arm / filename, arms[arm]["trace"], reference)
            if reference is None:
                reference = trace
            climbs[name][arm] = climb_breakdown(trace)
        candidates = dict(motion=arms["blind"], measured=arms["clock"], impulse=arms["spectrum"])
        checks[name] = passes(name, candidates, climbs[name]["spectrum"], vehicles)
    return checks, climbs


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    weights = json.loads((out / "lock.json").read_bytes())
    heads = load_heads(out, weights)
    progress(out, stage="Checking transfer")
    streams, encoder, parent = inputs(root, out, evaluation=True)
    if weights["parent"] != fingerprint(parent) or weights["encoder"] != fingerprint(encoder):
        raise ValueError("Unexpected parent")
    banks = {k: bank(s) for k, s in streams.items()}
    extra = {}
    clocks = {}
    for k, s in streams.items():
        check_history(banks[k])
        base, frequency = separate(s)
        extra[k] = torch.cat([observed(base), frequency], 1)
        ticks = s.data.sensor[:, :, 12:].reshape(-1, 200, 8)[:, :, 6:]
        clocks[k] = dict(rows=len(ticks), meanNewSamplesPerSecond=ticks.sum(1).mean(0).tolist())
    models = {arm: (encoder, net) for arm, net in heads.items()}
    data = compare_streams(out, models, banks, realtime, extra=extra)
    vehicles = len({v.split("/")[0] for v in streams["transfer"].flights})
    priors = root / "impulse24-01"
    checks, climbs = assess(
        out, data["scores"], vehicles, json.loads((priors / "results.json").read_bytes()), priors
    )
    if (
        data["n"] != 1792 + len(streams["transfer"].flights)
        or any(fingerprint(net) != weights["arms"][k]["hash"] for k, net in heads.items())
        or weights["encoder"] != fingerprint(encoder)
    ):
        raise ValueError("Incomplete replay or changed weights")
    state = dict(stage="Complete", **data)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            climbs=climbs,
            weights=weights,
            transfer=digest(out / "transfer.json"),
            vehicles=vehicles,
            clocks=clocks,
            retrospective=["euroc", "manual", "pattern", "development"],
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
