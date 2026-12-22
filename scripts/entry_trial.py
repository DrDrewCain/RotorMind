"""Development-only comparison of first entry and endpoint presence supervision."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch import Tensor, nn
from . import brake_trial, lift_trial
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .flight_entry import ARMS, Entry, arrivals, classes, loss, observations
from .flight_lift import Lift, supplement
from .harmonic_flight import Harmonic
from .harmonic_trial import features
from .motion_experts import SOURCES
from .public_flight import cohort
from .public_trial import check_history
from .recorded_words import digest
from .revision_trial import Examples, optimize, replay
from .turn_trial import save
from .util_field import motion_keys
from .world_adapter import fingerprint

SPEC = brake_trial.SPEC.with_name("flight-entry.json")
SEED = 7157


@torch.no_grad()
def prepare(b: Bank, hop: int, encoder: Dynamics, parent: Lift) -> Examples:
    h = b.series[:, :21]
    x, r, wave = features(Bank(h, torch.empty(0), b.flights), encoder, hop)
    view = torch.cat([x, wave.flatten(1), supplement(h[:, :, :3], b.flights, hop)], 1)
    prior = torch.cat(
        [parent(v, expert)[0] for v, expert in zip(view.split(512), r.split(512), strict=True)]
    )
    target, first = arrivals(b.series[:, 20:, :3])
    empty = h.new_empty(len(h), 0)
    return Examples(observations(h, prior), classes(h), target, first, empty, empty.bool())


def cost(mode: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    pred, obj = loss(net(batch.inputs), batch.logits, batch.outcome, batch.later, mode)
    return pred[:, None], obj


def fit(out: Path, training: list[Bank], encoder: Dynamics, parent: Lift, previous: dict) -> dict:
    groups = []
    for k, b, hop in zip(
        (*SOURCES, "airborne", "position"), training, (1, 20, 1, 1, 20, 20), strict=True
    ):
        progress(out, stage="Encoding", source=k, n=len(b.flights))
        groups.append(prepare(b, hop, encoder, parent))
    models = {}
    (out / "phase").mkdir()
    for name in ARMS:
        (out / name).mkdir()
        torch.manual_seed(SEED)
        model = Entry(parent)
        item = optimize(out, name, model.entry, groups, SEED, "entry.pt", cost)
        models[name] = dict(**item, hash=fingerprint(model))
    if len({(m["initial"], m["draws"], tuple(m["seen"])) for m in models.values()}) != 1:
        raise ValueError("Unmatched training")
    lock = dict(
        policy=digest(SPEC),
        models=models,
        windows=previous["windows"],
        receipts=previous["receipts"],
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
    )
    save(out, "lock", lock)
    return lock


def load_readers(
    out: Path,
    parent: Lift,
    phase: Harmonic,
    lock: dict,
    *,
    names: tuple[str, ...] = ARMS,
    spec: Path = SPEC,
) -> dict[str, Harmonic]:
    if (
        json.loads((out / "lock.json").read_bytes()) != lock
        or lock["parent"] != fingerprint(parent)
        or lock["policy"] != digest(spec)
    ):
        raise ValueError("Modified experiment")
    models: dict[str, Harmonic] = {"phase": phase}
    for name in names:
        path = out / name / "entry.pt"
        item = lock["models"][name]
        if digest(path) != item["sha"]:
            raise ValueError("Modified reader")
        net = Entry(parent)
        net.entry.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net) != item["hash"]:
            raise ValueError("Wrong parent or reader")
        models[name] = net.eval().requires_grad_(False)
    return models


def training_sources(
    root: Path, out: Path
) -> tuple[Dynamics, Lift, Harmonic, dict, list[Bank], Bank, list[Bank], dict]:
    out.mkdir(exist_ok=False)
    prior = root / "brake43-01"
    cfg = json.loads(SPEC.read_bytes())
    if (
        digest(prior / "lock.json") != cfg["reference"]
        or digest(prior / "results.json") != cfg["prior"]
        or digest(brake_trial.SPEC) != cfg["policy"]
    ):
        raise ValueError("Changed training protocol")
    reference = json.loads((prior / "lock.json").read_bytes())
    encoder, ancestors, previous, learn, banks, known, receipts, _ = lift_trial.sources(root, out)
    parents, _ = lift_trial.load_readers(root / "lift41-01", encoder, ancestors)
    parent = parents["airborne"]
    if (
        not isinstance(parent, Lift)
        or fingerprint(parent) != reference["parent"]
        or fingerprint(encoder) != reference["encoder"]
    ):
        raise ValueError("Changed parent")
    field = root / "external/brake43"
    if digest(field / "train.json") != json.loads(brake_trial.SPEC.read_bytes())["train"]:
        raise ValueError("Changed training partition")
    added, ledger = cohort(
        field,
        json.loads((field / "train.json").read_bytes()),
        "train",
        known,
        training_extension=True,
    )
    check_history(added)
    save(out, "position", ledger)
    receipts["position"] = digest(out / "position.json")
    learn = learn[:5] + [added]
    if receipts != reference["receipts"] or [len(b.flights) for b in learn] != reference["windows"]:
        raise ValueError("Changed training recordings")
    dev = banks["development"]._replace(command=torch.empty(0))
    if any(set(dev.flights) & set(b.flights) or motion_keys(dev) & motion_keys(b) for b in learn):
        raise ValueError("Training overlap")
    return (
        encoder,
        parent,
        ancestors["phase"],
        previous,
        learn,
        dev,
        known + list(banks.values()),
        reference,
    )


def study(root: Path, out: Path) -> None:
    original = digest(SPEC)
    prior = root / "brake43-01"
    encoder, parent, phase, previous, learn, dev, _, reference = training_sources(root, out)
    lock = fit(out, learn, encoder, parent, reference)
    models = load_readers(out, parent, phase, lock)
    result = replay(
        root,
        out,
        {"development": dev},
        encoder,
        models,
        previous,
        names=ARMS,
        supplement=supplement,
        include_history=True,
    )
    scores = result["progress"]["scores"]["development"]
    previous_scores = json.loads((prior / "results.json").read_bytes())["progress"]["scores"][
        "development"
    ]
    if (
        original != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
        or scores["phase"]["trace"] != previous_scores["phase"]["trace"]
        or any(fingerprint(models[k]) != lock["models"][k]["hash"] for k in ARMS)
    ):
        raise ValueError("Changed replay or parent")
    result["checks"]["development"] &= all(
        scores["presence"][m]["correct"] >= previous_scores["brake"][m]["correct"]
        for m in ("fixed", "adaptive")
    )
    save(
        out,
        "results",
        dict(**result, weights=lock, deployed=False, developmentOnly=True, overlap=0),
    )
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
