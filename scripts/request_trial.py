"""Marginalize a learned controller request at inference on recorded flights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor, nn

from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .flight_request import Movement, auxiliary, joint, requests, rotate
from .flight_revision import ARMS, signals
from .flight_update import segments
from .harmonic_flight import Harmonic
from .harmonic_trial import features
from .motion_experts import SOURCES
from .public_flight import cohort, selection
from .public_trial import check_history
from .px4_trial import audit
from .recorded_words import digest
from .revision_trial import (
    SPEC as PARENT,
    Examples,
    field_history,
    optimize,
    recordings,
    replay,
    restore,
)
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PARENT.with_name("flight-request.json")
SEED = 7152


def px4_requests(root: Path, flights: list[str], split: str, offsets: np.ndarray) -> Tensor:
    folder = root / "external/px4forecast"
    clocks = audit(folder)[split]
    if flights != [k for k, ts in clocks.items() for _ in ts]:
        raise ValueError("Unexpected request clocks")
    refs = []
    for a, end in segments(flights):
        key = flights[a]
        times = clocks[key][:, None] + offsets
        with np.load(folder / "data/flights" / (key + ".npz"), allow_pickle=False) as f:
            v = requests(f["setpoint_timestamp_us"], f["setpoint_value"][:, 3:6], times.flatten())
            refs.append(v.reshape(end - a, len(offsets)))
    return torch.cat(refs)


@torch.no_grad()
def inputs(b: Bank, hop: int, encoder: Dynamics, phase: Harmonic) -> tuple[Tensor, Tensor]:
    x, route, wave = features(Bank(b.series[:, :21], torch.empty(0), b.flights), encoder, hop)
    obs = torch.cat([x, wave.flatten(1)], 1)
    prior = torch.cat(
        [phase(p, r)[0] for p, r in zip(obs.split(512), route.split(512), strict=True)]
    )
    return signals(obs, prior), prior


def cost(name: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    pred, control = joint(batch.logits, net(batch.inputs))
    target = batch.other if name == "shifted" else batch.later
    return pred, auxiliary(pred, control, batch.outcome, target, batch.valid & (name != "outcome"))


def fit(
    root: Path, out: Path, learn: list[Bank], encoder: Dynamics, phase: Harmonic
) -> tuple[dict[str, Harmonic], dict]:
    batches = []
    for source, b, hop in zip(SOURCES, learn, (1, 20, 1, 1), strict=True):
        progress(out, stage="Encoding", source=source, n=len(b.flights))
        obs, prior = inputs(b, hop, encoder, phase)
        terminal = directions(b.series[:, -1, :3])
        ref = torch.full_like(terminal, -1)
        if source == "px4":
            ref = px4_requests(root, b.flights, "train", np.array([500000]))[:, 0]
        other, valid = rotate(ref, b.flights)
        batches.append(Examples(obs, prior, terminal, ref, other, valid))
    if not batches[1].valid.any() or any(batches[k].valid.any() for k in (0, 2, 3)):
        raise ValueError("Unexpected controller supervision")
    arms = {"phase": phase}
    models = {}
    (out / "phase").mkdir()
    for name in ARMS:
        (out / name).mkdir()
        torch.manual_seed(SEED)
        student = Movement().requires_grad_(False).eval()
        student.load_state_dict({**student.state_dict(), **phase.state_dict()})
        models[name] = optimize(out, name, student.switch, batches, SEED, "request.pt", cost)
        arms[name] = student
    if len({(m["draws"], m["initial"]) for m in models.values()}) != 1:
        raise ValueError("Mismatched initial states or draws")
    lock = dict(
        policy=digest(SPEC),
        encoder=fingerprint(encoder),
        windows=[len(b.flights) for b in learn],
        eligible=[int(b.valid.sum()) for b in batches],
        models=models,
        hashes={k: fingerprint(v) for k, v in arms.items()},
    )
    save(out, "lock", lock)
    return arms, lock


def transfer(root: Path, out: Path, known: list[Bank], cfg: dict, previous: dict) -> Bank:
    ext = root / "external"
    path = ext / "switch39"
    if (
        digest(path / "selection.json") != cfg["selection"]
        or digest(path / "protocol.json") != cfg["protocol"]
    ):
        raise ValueError("Changed transfer plan")
    prior = field_history(root, out, known, json.loads(PARENT.read_bytes()), previous)
    for key, value in json.loads((root / "lead37-01/results.json").read_bytes())[
        "receipts"
    ].items():
        if digest(out / (key + ".json")) != value:
            raise ValueError("Changed previous source")
    route = selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=tuple(
            ext / k / "selection.json"
            for k in ("force30", "compass32", "harmonic36", "lead37", "switch39")
        ),
    )
    sample, ledger = cohort(path, route, "transfer", known + prior, next_sample=True)
    check_history(sample)
    save(out, "switch39", ledger)
    return sample


def study(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking sources")
    cfg = json.loads(SPEC.read_bytes())
    original = digest(SPEC)
    parent = root / "lead37-01"
    if (
        digest(parent / "lock.json") != cfg["reference"]
        or digest(parent / "results.json") != cfg["traces"]
        or digest(PARENT) != cfg["policy"]
    ):
        raise ValueError("Changed parent experiments")
    encoder, _, phase, previous = restore(root, json.loads(PARENT.read_bytes()))
    learn, banks, known = recordings(root, out, previous, include_px4=True)
    arms, lock = fit(root, out, learn, encoder, phase)
    progress(out, stage="Checking new aircraft")
    banks["transfer"] = transfer(root, out, known, cfg, previous)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(root, out, banks, encoder, arms, previous)
    if (
        digest(SPEC) != original
        or original != lock["policy"]
        or json.loads((out / "lock.json").read_bytes()) != lock
        or lock["encoder"] != fingerprint(encoder)
        or lock["hashes"]["phase"] != previous["weights"]["hashes"]["phase"]
        or any(fingerprint(m) != lock["hashes"][k] for k, m in arms.items())
        or any(digest(out / k / "request.pt") != lock["models"][k]["sha"] for k in ARMS)
    ):
        raise ValueError("Changed policy or parameters")
    save(
        out,
        "results",
        dict(
            **result,
            weights=lock,
            deployed=False,
            moving=previous["moving"],
            overlap=0,
            receipts={
                k: digest(out / (k + ".json"))
                for k in ("uncal", "compass32", "harmonic36", "lead37", "switch39")
            },
        ),
    )
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
