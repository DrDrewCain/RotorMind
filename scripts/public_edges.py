"""Include short flights and end-of-flight examples without sharing feedback between runs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from .context_climb import compare_streams
from .context_replay import locked
from .context_trial import Group, examples, fit, progress
from .direction_chain import observe
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context
from .flight_update import STEPS_PER_CLIP, past_outcomes, segments
from .public_flight import PLAN, cohort, selection
from .public_trial import audit_climbs, check_history, passes, prepare
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import load_inputs
from .transition_trial import splits
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PLAN.with_name("public-edges.json")


def boundary_group(b: Bank, net: Dynamics) -> Group:
    check_history(b)
    n = len(b.flights)
    if n == 0:
        raise ValueError("No training flights")
    offsets = torch.arange(n)[:, None] + torch.arange(STEPS_PER_CLIP)
    idx = offsets % n
    ids = torch.empty(n, dtype=torch.long)
    for key, (i, j) in enumerate(segments(b.flights)):
        ids[i:j] = key
    if int(ids[-1]) == 0:
        raise ValueError("Packing requires multiple flights")
    target = directions(b.series[:, 25::5, :3].flatten(0, 1)).view(-1, 4)
    return Group(*observe(b, net), past_outcomes(b.series), target, idx, ids)


def train(root: Path, source: Path, control: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training flights")
    ref = json.loads((control / "lock.json").read_bytes())
    parent = locked(source)["attention"]
    encoder, known = load_inputs(root)
    if (
        ref["policy"] != digest(PLAN)
        or fingerprint(parent) != ref["parent"]
        or ref["parent"] != json.loads(PLAN.read_bytes())["parent"]
        or fingerprint(encoder) != ref["initial"]
        or digest(control / "train.json") != ref["training"]
    ):
        raise ValueError("Unmatched controls")
    folder = root / "external/px4open23"
    plan = selection(folder)
    training, dev, test = splits(root, known)
    new, meta = cohort(folder, plan, "train", training + dev + test)
    if meta != json.loads((control / "train.json").read_bytes()):
        raise ValueError("Different aircraft")
    groups = [examples(b, encoder, k) for b, k in zip(training, [20, 1, 20, 20], strict=True)]
    fresh = boundary_group(new, encoder)
    net = deepcopy(encoder).train().requires_grad_(True)
    exposure = torch.zeros(len(fresh.x), dtype=torch.long)
    model = fit(
        groups + [fresh],
        "attention",
        out,
        parent=parent,
        joint=net,
        series=[b.series for b in training + [new]],
        exposure=exposure,
    )
    mask = exposure > 0
    unique = {f.split("/")[0] for f, used in zip(new.flights, mask.tolist(), strict=True) if used}
    support = torch.bincount(fresh.target[mask, -1], minlength=7).tolist()
    if int(exposure.sum()) != 83200 or fingerprint(net.encoder) == ref["initialEncoder"]:
        raise ValueError("Incorrect budget or frozen encoder")
    torch.save(net.state_dict(), out / "dynamics.pt")
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            control=digest(control / "lock.json"),
            weights=digest(out / "dynamics.pt"),
            file=digest(out / "attention.pt"),
            hash=fingerprint(model),
            dynamics=fingerprint(net),
            vehicles=len(unique),
            counts=support,
            forecasts=sum(support),
            total=int(exposure.sum()),
        ),
    )
    progress(out, stage="Weights locked", forecasts=sum(support), climbs=support[3])


def replay(root: Path, control: Path, out: Path, realtime: bool) -> None:
    info = json.loads((out / "lock.json").read_bytes())
    old = json.loads((control / "results.json").read_bytes())
    if (
        info["policy"] != digest(SPEC)
        or info["control"] != digest(control / "lock.json")
        or info["file"] != digest(out / "attention.pt")
        or info["weights"] != digest(out / "dynamics.pt")
        or old["transfer"] != digest(control / "transfer.json")
    ):
        raise ValueError("Unpinned comparison")
    progress(out, stage="Checking transfer")
    model = Context().eval().requires_grad_(False)
    net = Dynamics().eval().requires_grad_(False)
    net.load_state_dict(torch.load(out / "dynamics.pt", map_location="cpu", weights_only=True))
    model.load_state_dict(torch.load(out / "attention.pt", map_location="cpu", weights_only=True))
    if fingerprint(model) != info["hash"] or fingerprint(net) != info["dynamics"]:
        raise ValueError("Unmatched weights")
    study = prepare(root, control, reuse=True)
    if old["weights"] != study.info:
        raise ValueError("Control modified")
    for b in study.banks.values():
        check_history(b)
    models = {"joint": study.models["joint"], "edges": (net, model)}
    for key in models:
        (out / key).mkdir(exist_ok=True)
    data = compare_streams(out, models, study.banks, realtime)
    checks = {}
    for k, row in data["scores"].items():
        controls = old["progress"]["scores"][k]
        if row["joint"] != controls["joint"]:
            raise ValueError("Failed to reproduce control")
        candidate = row["edges"]
        checks[k] = (
            info["counts"][3] == 265
            and passes({**controls, "joint": candidate}, k, old["vehicles"])
            and all(
                candidate[m]["correct"] >= row["joint"][m]["correct"] for m in ("fixed", "adaptive")
            )
        )
    if fingerprint(model) != info["hash"] or fingerprint(net) != info["dynamics"]:
        raise ValueError("Changed during replay")
    state = dict(stage="Complete", **data)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            weights=info,
            control=digest(control / "results.json"),
            retrospective=True,
            deployed=False,
        ),
    )
    save(out, "progress", state)
    audit_climbs(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-from", type=Path)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train_from is not None:
        train(args.root, args.train_from, args.control, args.out)
    else:
        replay(args.root, args.control, args.out, args.realtime)
