"""Development-only comparison of fixed and jointly updated flight encoders."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from .context_climb import compare_streams
from .context_trial import examples, progress
from .dynamics_trial import Bank, data
from .envelope_trial import aligned
from .flight_dynamics import Dynamics
from .force_flight import Force, history, labels
from .force_trial import SPEC as REFERENCE, errors, initialize, models, train_arm
from .impulse_trial import forecast_gate
from .load_trial import thrust
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = REFERENCE.with_name("force-encoder.json")


def verify_pair(info: dict, reference: dict) -> None:
    for key in ("draws", "exposure", "pxSeen", "initial_lr", "params"):
        if info[key] != reference[key]:
            raise ValueError(f"Unmatched flight training field {key}")


@torch.inference_mode()
def evaluate(
    out: Path, name: str, bank: Bank, arms: dict[str, tuple[Dynamics, Force]], realtime: bool
) -> dict:
    check_history(bank)
    progress(out, stage="Replaying", split=name)
    folder = out / name
    for key in arms:
        (folder / key).mkdir(parents=True)
    # Controls are excluded before constructing the replay stream.
    bank = bank._replace(command=torch.empty(0))
    state = compare_streams(
        folder, dict(arms), {name: bank}, realtime, extra={name: history(bank.series[:, :21])}
    )
    scores = state["scores"][name]
    reference = None
    climbs: dict = {}
    velocity: dict = {}
    for key, (encoder, head) in arms.items():
        rows = aligned(folder / key / (name + "-attention.jsonl"), scores[key]["trace"], reference)
        reference = rows
        climbs[key] = climb_breakdown(rows)
        velocity[key] = errors(bank, encoder, head, rows)["intervals"][-1]
    ok = forecast_gate(
        name,
        scores["joint"],
        scores["fixed"],
        scores["fixed"],
        climbs["joint"],
        len(set(bank.flights)),
    )
    return dict(
        state=state,
        climbs=climbs,
        velocity=velocity,
        passed=ok and velocity["joint"]["velocity"] <= velocity["fixed"]["velocity"],
    )


def study(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training data")
    prior = root / "force30-01"
    policy = digest(SPEC)
    if digest(prior / "lock.json") != json.loads(SPEC.read_bytes())["reference"]:
        raise ValueError("Unexpected reference model")
    lock = json.loads((prior / "lock.json").read_bytes())
    parent, encoder = initialize(root)
    if (
        digest(REFERENCE) != lock["policy"]
        or fingerprint(parent) != lock["parent"]
        or fingerprint(encoder) != lock["encoder"]
    ):
        raise ValueError("Changed training inputs")
    fixed = models(prior, lock)["learned"]
    banks, dev, _ = data(root)
    groups = []
    for bank, stride in zip(banks, (20, 1), strict=True):
        g = examples(bank._replace(command=torch.empty(0)), encoder, stride)
        groups.append(g._replace(x=torch.cat([g.x, history(bank.series[:, :21])], 1)))
    refs = [labels(banks[0].series, None), labels(banks[1].series, thrust(root, "train", banks[1]))]
    joint = deepcopy(encoder).train().requires_grad_(True)
    info = train_arm(
        "learned", parent, out, groups, refs, joint=joint, series=[b.series for b in banks]
    )
    verify_pair(info, lock["arms"]["learned"])
    if fingerprint(joint.encoder) == fingerprint(encoder.encoder):
        raise ValueError("Unchanged learned representation")
    weights = out / "dynamics.pt"
    torch.save(joint.state_dict(), weights)
    meta = dict(
        policy=policy,
        controller=info,
        encoder=fingerprint(joint.encoder),
        original=fingerprint(encoder.encoder),
        network=fingerprint(joint),
        file=digest(weights),
        trainableDynamics=sum(p.numel() for p in joint.parameters() if p.requires_grad),
    )
    save(out, "lock", meta)
    candidate = Dynamics().requires_grad_(False).eval()
    candidate.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    head = Force("learned").requires_grad_(False).eval()
    head.load_state_dict(torch.load(out / "attention.pt", weights_only=True, map_location="cpu"))
    arms = {"fixed": (encoder, fixed), "joint": (candidate, head)}
    expected = [lock["encoder"], lock["arms"]["learned"]["hash"], meta["network"], info["hash"]]
    results = {}
    for name, b in zip(("development", "px4dev"), dev, strict=True):
        if [fingerprint(m) for pair in arms.values() for m in pair] != expected:
            raise ValueError("Changed evaluation weights")
        results[name] = evaluate(out, name, b, arms, name == "development")
        save(out / name, "results", results[name])
    if (
        digest(SPEC) != policy
        or [fingerprint(m) for pair in arms.values() for m in pair] != expected
    ):
        raise ValueError("Changed study")
    save(out, "results", dict(development=results, lock=meta, deployed=False))
    progress(out, stage="Complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
