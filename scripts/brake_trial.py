"""Test empirical stopping distance and prior turnarounds at fixed forecast times."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import lift_trial as parent, retune_trial
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_brake import Braking, CONTEXT, RULES, inputs, reader_input, supplement
from .flight_lift import Lift
from .harmonic_flight import Harmonic
from .harmonic_trial import features
from .instrument_motion import AXES
from .motion_experts import SOURCES
from .public_flight import cohort
from .public_trial import check_history
from .recorded_words import digest
from .revision_trial import Examples, optimize, replay
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = parent.SPEC.with_name("flight-brake.json")
SEED = 7156


@torch.no_grad()
def prepare(b: Bank, hop: int, encoder: Dynamics, base: Lift) -> Examples:
    if b.series.shape != (len(b.flights), 41, 6):
        raise ValueError("Expected aligned two-second windows")
    h = b.series[:, :21]
    empty = h.new_empty(len(h), 0)
    x, r, wave = features(Bank(h, torch.empty(0), b.flights), encoder, hop)
    obs = torch.cat([x, wave.flatten(1), supplement(h[:, :, :3], b.flights, hop)], 1)
    prior = torch.cat(
        [
            base(view[:, :CONTEXT], expert)[0]
            for view, expert in zip(obs.split(512), r.split(512), strict=True)
        ]
    )
    target = b.series[:, -1, :3]
    signed = target @ AXES.to(target).T
    signed[:, 0] = 0.25 - target.abs().amax(1)
    return Examples(
        inputs(obs, prior), prior, directions(target), signed.asinh(), empty, empty.bool()
    )


def cost(mode: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    adjustment = net(reader_input(batch.inputs, mode))
    y = batch.logits[:, -1] + adjustment[:, :, 0]
    loss = F.cross_entropy(y, batch.outcome) + 0.25 * F.smooth_l1_loss(
        adjustment[:, :, 1], batch.later, beta=0.2
    )
    return y[:, None], loss


def fit(out: Path, learn: list[Bank], encoder: Dynamics, base: Lift, receipts: dict) -> None:
    batches = []
    for k, b, hop in zip(
        (*SOURCES, "airborne", "position"), learn, (1, 20, 1, 1, 20, 20), strict=True
    ):
        progress(out, stage="Encoding", source=k, n=len(b.flights))
        batches.append(prepare(b, hop, encoder, base))
    models = {}
    hashes = {}
    (out / "phase").mkdir()
    for mode in RULES:
        (out / mode).mkdir()
        torch.manual_seed(SEED)
        net = Braking(base, mode)
        models[mode] = optimize(out, mode, net.braking, batches, SEED, "braking.pt", cost)
        hashes[mode] = fingerprint(net)
    if len({(m["initial"], m["draws"], tuple(m["seen"])) for m in models.values()}) != 1:
        raise ValueError("Unmatched examples or starting weights")
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            encoder=fingerprint(encoder),
            parent=fingerprint(base),
            models=models,
            hashes=hashes,
            receipts=receipts,
            windows=[len(b.flights) for b in learn],
        ),
    )


def load_readers(
    out: Path, encoder: Dynamics, parents: dict[str, Harmonic]
) -> tuple[dict[str, Harmonic], dict]:
    lock = json.loads((out / "lock.json").read_bytes())
    base = parents["airborne"]
    if (
        not isinstance(base, Lift)
        or lock["policy"] != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
        or lock["parent"] != fingerprint(base)
        or set(lock["models"]) != set(RULES)
    ):
        raise ValueError("Changed parent or treatment")
    arms = {"phase": parents["phase"]}
    for mode in RULES:
        path = out / mode / "braking.pt"
        meta = lock["models"][mode]
        if digest(path) != meta["sha"]:
            raise ValueError("Modified weights")
        net = Braking(base, mode)
        net.braking.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net.braking) != meta["rank"] or fingerprint(net) != lock["hashes"][mode]:
            raise ValueError("Reader mismatch")
        arms[mode] = net.eval().requires_grad_(False)
    return arms, lock


def verify_scores(out: Path, folder: Path, result: dict, reference: dict, prior: dict) -> None:
    for k, old in prior["progress"]["scores"].items():
        current = result["progress"]["scores"][k]
        filename = Path("phase") / (k + "-attention.jsonl")
        ref = aligned(folder / filename, old["phase"]["trace"])
        if aligned(out / filename, current["phase"]["trace"], ref) != ref:
            raise ValueError("Changed phase benchmark")
        for mode in ("fixed", "adaptive"):
            hits = current["brake"][mode]["correct"]
            result["checks"][k] &= hits >= old["joint"][mode]["correct"]
            if k in reference["progress"]["scores"]:
                result["checks"][k] &= (
                    hits >= reference["progress"]["scores"][k]["airborne"][mode]["correct"]
                )


def study(root: Path, out: Path, *, resume: bool = False) -> None:
    if resume:
        if (
            not (out / "lock.json").is_file()
            or (out / "results.json").exists()
            or any(out.glob("*/*-attention.jsonl"))
        ):
            raise ValueError("Resume requires locked weights and unscored trials")
    else:
        out.mkdir(exist_ok=False)
    original = digest(SPEC)
    cfg = json.loads(SPEC.read_bytes())
    ext = root / "external"
    field = ext / "brake43"
    folder = root / "retune42-01"
    old = root / "lift41-01"
    for key, path in {
        "selection": field / "selection.json",
        "train": field / "train.json",
        "protocol": field / "protocol.json",
        "policy": retune_trial.SPEC,
        "reference": old / "lock.json",
        "airborne": old / "results.json",
        "traces": folder / "results.json",
    }.items():
        if digest(path) != cfg[key]:
            raise ValueError("Changed reservation or reference")
    later = ext / "retune42/selection.json"
    if digest(later) != json.loads(retune_trial.SPEC.read_bytes())["selection"]:
        raise ValueError("Changed prior reservation")
    plan = parent.roster(
        ext,
        json.loads(parent.SPEC.read_bytes()),
        later=(later, field / "selection.json"),
        position_tail=field / "train.json",
    )
    encoder, ancestors, previous, learn, banks, known, receipts, prior_plan = parent.sources(
        root, out
    )
    parents, receipt = parent.load_readers(old, encoder, ancestors)
    base = parents["airborne"]
    if (
        not isinstance(base, Lift)
        or receipts != receipt["receipts"]
        or [len(b.flights) for b in learn] != receipt["windows"]
    ):
        raise ValueError("Changed training files")
    parent.transfer(root, out, prior_plan, known, banks)
    banks["fresh"], ledger = cohort(
        later.parent,
        json.loads(later.read_bytes()),
        "transfer",
        known + [banks["transfer"], banks["departures"]],
        next_sample=True,
    )
    check_history(banks["fresh"])
    save(out, "fresh", ledger)
    prior = json.loads((folder / "results.json").read_bytes())
    if any(digest(out / (k + ".json")) != v for k, v in prior["receipts"].items()):
        raise ValueError("Evaluation logs changed")
    history = known + [banks[k] for k in ("transfer", "departures", "fresh")]
    added, ledger = cohort(
        field,
        json.loads((field / "train.json").read_bytes()),
        "train",
        history,
        training_extension=True,
    )
    check_history(added)
    save(out, "position", ledger)
    receipts["position"] = digest(out / "position.json")
    training = learn[:5] + [added]
    if not resume:
        fit(out, training, encoder, base, receipts)
    arms, lock = load_readers(out, encoder, parents)
    if lock["windows"] != [len(b.flights) for b in training] or lock["receipts"] != receipts:
        raise ValueError("Changed training windows")
    progress(out, stage="Checking new aircraft")
    banks["unseen"], ledger = cohort(field, plan, "transfer", history + [added], next_sample=True)
    check_history(banks["unseen"])
    save(out, "unseen", ledger)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(root, out, banks, encoder, arms, previous, names=RULES, supplement=supplement)
    verify_scores(out, folder, result, json.loads((old / "results.json").read_bytes()), prior)
    if (
        original != digest(SPEC)
        or original != lock["policy"]
        or json.loads((out / "lock.json").read_bytes()) != lock
        or fingerprint(encoder) != lock["encoder"]
        or fingerprint(arms["phase"]) != previous["weights"]["hashes"]["phase"]
        or any(
            fingerprint(arms[k]) != lock["hashes"][k]
            or digest(out / k / "braking.pt") != lock["models"][k]["sha"]
            for k in RULES
        )
    ):
        raise ValueError("Modified weights or policy")
    save(
        out,
        "results",
        dict(
            **result,
            weights=lock,
            deployed=False,
            moving=previous["moving"],
            overlap=0,
            receipts={**prior["receipts"], **receipts, "unseen": digest(out / "unseen.json")},
        ),
    )
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, resume=args.resume)
