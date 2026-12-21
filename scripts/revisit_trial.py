"""Compare past exits matched by velocity alone or by velocity and displacement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import request_trial as parent
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_revisit import PhaseOnly, Revisit, RULES, retrieval, select_memory
from .harmonic_flight import Harmonic
from .motion_experts import SOURCES
from .public_flight import cohort, selection
from .public_trial import check_history
from .recorded_words import digest
from .revision_trial import Examples, optimize, recordings, replay, restore
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = parent.SPEC.with_name("flight-revisit.json")
SEED = 7153


def cost(mode: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    context = select_memory(batch.later, mode)
    x = torch.cat((batch.inputs, context.asinh()), -1)
    y = batch.logits[:, -1] + net(x).squeeze(-1)
    return y[:, None], F.cross_entropy(y, batch.outcome)


def fit(
    out: Path, learn: list[Bank], encoder: Dynamics, phase: Harmonic
) -> tuple[dict[str, Harmonic], dict]:
    batches = []
    for source, b, hop in zip(SOURCES, learn, (1, 20, 1, 1), strict=True):
        progress(out, stage="Encoding", source=source, n=len(b.flights))
        inputs, prior = parent.inputs(b, hop, encoder, phase)
        context = retrieval(b.series[:, :21, :3], b.flights, hop)
        target = directions(b.series[:, -1, :3])
        empty = torch.empty(len(target), 0)
        batches.append(Examples(inputs, prior, target, context, empty, empty.bool()))
    reference = PhaseOnly("phase").requires_grad_(False).eval()
    reference.load_state_dict(phase.state_dict())
    arms: dict[str, Harmonic] = {"phase": reference}
    models = {}
    (out / "phase").mkdir()
    for name in RULES:
        (out / name).mkdir()
        torch.manual_seed(SEED)
        model = Revisit(name).requires_grad_(False).eval()
        model.load_state_dict({**model.state_dict(), **phase.state_dict()})
        models[name] = optimize(out, name, model.reader, batches, SEED, "reader.pt", cost)
        arms[name] = model
    if len({(m["initial"], m["draws"]) for m in models.values()}) != 1:
        raise ValueError("Mismatched training")
    lock = dict(
        policy=digest(SPEC),
        encoder=fingerprint(encoder),
        windows=[len(b.flights) for b in learn],
        models=models,
        hashes={k: fingerprint(v) for k, v in arms.items()},
    )
    save(out, "lock", lock)
    return arms, lock


def field_history(
    root: Path, out: Path, known: list[Bank], cfg: dict, previous: dict, study39: dict
) -> list[Bank]:
    ext = root / "external"
    path = ext / "revisit40"
    if (
        digest(path / "selection.json") != cfg["selection"]
        or digest(path / "protocol.json") != cfg["protocol"]
    ):
        raise ValueError("Changed aircraft reservations")
    prior = parent.field_history(root, out, known, json.loads(parent.PARENT.read_bytes()), previous)
    names = ("force30", "compass32", "harmonic36", "lead37", "switch39")
    old = json.loads(parent.SPEC.read_bytes())
    for key in ("selection", "protocol"):
        if digest(ext / "switch39" / (key + ".json")) != old[key]:
            raise ValueError("Changed prior aircraft sample")
    history, ledger = cohort(
        ext / "switch39",
        json.loads((ext / "switch39/selection.json").read_bytes()),
        "transfer",
        known + prior,
        next_sample=True,
    )
    save(out, "switch39", ledger)
    for key, value in study39["receipts"].items():
        if digest(out / (key + ".json")) != value:
            raise ValueError("Changed previous cohort")
    plan = selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=tuple(ext / k / "selection.json" for k in (*names, "revisit40")),
    )
    sample, ledger = cohort(path, plan, "transfer", known + prior + [history], next_sample=True)
    check_history(sample)
    save(out, "revisit40", ledger)
    return prior + [history, sample]


def transfer(
    root: Path, out: Path, known: list[Bank], cfg: dict, previous: dict, study39: dict
) -> Bank:
    return field_history(root, out, known, cfg, previous, study39)[-1]


def load_readers(out: Path, encoder: Dynamics, phase: Harmonic) -> tuple[dict[str, Harmonic], dict]:
    lock = json.loads((out / "lock.json").read_bytes())
    if (
        lock["policy"] != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
        or lock["hashes"]["phase"] != fingerprint(phase)
        or set(lock["models"]) != set(RULES)
    ):
        raise ValueError("Changed model or evaluation plan")
    reference = PhaseOnly("phase").requires_grad_(False).eval()
    reference.load_state_dict(phase.state_dict())
    arms: dict[str, Harmonic] = {"phase": reference}
    for mode in RULES:
        meta = lock["models"][mode]
        path = out / mode / "reader.pt"
        if digest(path) != meta["sha"]:
            raise ValueError("Wrong reader file")
        model = Revisit(mode).requires_grad_(False).eval()
        model.load_state_dict({**model.state_dict(), **phase.state_dict()})
        model.reader.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(model.reader) != meta["rank"] or fingerprint(model) != lock["hashes"][mode]:
            raise ValueError("Wrong model identity")
        arms[mode] = model
    return arms, lock


def study(root: Path, out: Path, *, resume: bool = False) -> None:
    if resume:
        if (
            not (out / "lock.json").is_file()
            or (out / "results.json").exists()
            or any(out.glob("*/*-attention.jsonl"))
        ):
            raise ValueError("Resume requires trained readers with no scored traces")
    else:
        out.mkdir(exist_ok=False)
    progress(out, stage="Checking sources")
    original = digest(SPEC)
    cfg = json.loads(SPEC.read_bytes())
    folder = root / "switch39-01"
    if (
        digest(parent.SPEC) != cfg["policy"]
        or digest(folder / "lock.json") != cfg["reference"]
        or digest(folder / "results.json") != cfg["traces"]
    ):
        raise ValueError("Changed parent trial")
    study39 = json.loads((folder / "results.json").read_bytes())
    encoder, _, phase, previous = restore(root, json.loads(parent.PARENT.read_bytes()))
    learn, banks, known = recordings(root, out, previous, include_px4=True)
    if not resume:
        fit(out, learn, encoder, phase)
    arms, lock = load_readers(out, encoder, phase)
    if lock["windows"] != [len(b.flights) for b in learn]:
        raise ValueError("Changed training windows")
    progress(out, stage="Checking new aircraft")
    banks["transfer"] = transfer(root, out, known, cfg, previous, study39)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(root, out, banks, encoder, arms, previous, names=RULES, supplement=retrieval)
    for key in banks:
        if key == "transfer":
            continue
        filename = Path("phase") / (key + "-attention.jsonl")
        score = study39["progress"]["scores"][key]["phase"]
        ref = aligned(folder / filename, score["trace"])
        if aligned(out / filename, result["progress"]["scores"][key]["phase"]["trace"], ref) != ref:
            raise ValueError("Mismatched reference decisions")
    if (
        digest(SPEC) != original
        or original != lock["policy"]
        or json.loads((out / "lock.json").read_bytes()) != lock
        or fingerprint(encoder) != lock["encoder"]
        or lock["hashes"]["phase"] != previous["weights"]["hashes"]["phase"]
        or any(fingerprint(m) != lock["hashes"][k] for k, m in arms.items())
        or any(digest(out / k / "reader.pt") != lock["models"][k]["sha"] for k in RULES)
    ):
        raise ValueError("Changed weights or policy during replay")
    receipts = {k: digest(out / (k + ".json")) for k in (*study39["receipts"], "revisit40")}
    save(
        out,
        "results",
        dict(
            **result,
            weights=lock,
            deployed=False,
            moving=previous["moving"],
            overlap=0,
            receipts=receipts,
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
