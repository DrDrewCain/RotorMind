"""Controlled update of the airborne encoder on matched, route-free observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import lift_trial as parent
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_lift import Lift, supplement
from .flight_retune import RAW, RULES, Retuned, alignment
from .harmonic_flight import Harmonic
from .harmonic_trial import features
from .motion_experts import SOURCES, route
from .public_flight import cohort
from .public_trial import check_history
from .recorded_words import digest
from .retune_audit import diagnostics
from .revision_trial import Examples, optimize, replay
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = parent.SPEC.with_name("flight-retune.json")
SEED = 7155


@torch.no_grad()
def prepare(b: Bank, hop: int, encoder: Dynamics) -> Examples:
    if b.series.shape != (len(b.flights), 41, 6):
        raise ValueError("Expected one second each of past and future")
    h = b.series[:, :21]
    empty = h.new_empty((len(h), 0))
    x, _, wave = features(Bank(h, torch.empty(0), b.flights), encoder, hop)
    extra = supplement(h[:, :, :3], b.flights, hop)
    obs = torch.cat([x, wave.flatten(1), extra, h.flatten(1)], 1)
    y = directions(b.series[:, -1, :3])
    return Examples(obs, empty, y, b.series[:, 20:], empty, empty.bool())


def fit(out: Path, learn: list[Bank], encoder: Dynamics, base: Lift, receipts: dict) -> None:
    def cost(name: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
        if not isinstance(net, Retuned):
            raise ValueError("Expected a trainable flight reader")
        h = batch.inputs[:, -RAW:].reshape(-1, 21, 6)
        pred = net(batch.inputs, route(h))[0]
        loss = F.cross_entropy(pred[:, -1], batch.outcome)
        if name == "joint":
            loss = loss + 0.5 * alignment(net.motion, encoder, h, batch.later)
        return pred, loss

    batches = []
    for k, b, hop in zip((*SOURCES, "airborne"), learn, (1, 20, 1, 1, 20), strict=True):
        progress(out, stage="Encoding", source=k, n=len(b.flights))
        batches.append(prepare(b, hop, encoder))
    (out / "phase").mkdir()
    models = {}
    for name in RULES:
        (out / name).mkdir()
        net = Retuned(base, encoder, name)
        groups = [{"params": list(net.lift.parameters()), "lr": 0.0005}]
        if name != "locked":
            groups.append({"params": list(net.motion.encoder.parameters()), "lr": 0.0002})
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        meta = optimize(
            out, name, net, batches, SEED, "reader.pt", cost, optimizer=torch.optim.AdamW(groups)
        )
        changed = {"head": 0, "encoder": 0}
        for k, p in net.named_parameters():
            n = int((p != before[k]).sum())
            if k.startswith("lift."):
                changed["head"] += n
            elif k.startswith("motion.encoder."):
                changed["encoder"] += n
            elif n:
                raise ValueError("A protected layer changed")
        if not changed["head"] or bool(changed["encoder"]) != (name != "locked"):
            raise ValueError("Missing or unintended update")
        models[name] = dict(**meta, changed=changed, embedding=fingerprint(net.motion.encoder))
    if any(len({v[k] for v in models.values()}) != 1 for k in ("initial", "draws")):
        raise ValueError("Unmatched initialization or observations")
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            encoder=fingerprint(encoder),
            parent=fingerprint(base),
            models=models,
            receipts=receipts,
            hashes={name: m["rank"] for name, m in models.items()},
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
        raise ValueError("Changed treatment or parent")
    arms = {"phase": parents["phase"]}
    for name in RULES:
        path = out / name / "reader.pt"
        meta = lock["models"][name]
        net = Retuned(base, encoder, name)
        if digest(path) != meta["sha"] or fingerprint(net) != meta["initial"]:
            raise ValueError("Unexpected checkpoint")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if (
            fingerprint(net) != lock["hashes"][name]
            or fingerprint(net.motion.encoder) != meta["embedding"]
        ):
            raise ValueError("Unexpected embedding or reader")
        arms[name] = net.requires_grad_(False).eval()
    return arms, lock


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
    folder = root / "lift41-01"
    ext = root / "external"
    field = ext / "retune42"
    for key, path in {
        "selection": field / "selection.json",
        "protocol": field / "protocol.json",
        "policy": parent.SPEC,
        "reference": folder / "lock.json",
        "traces": folder / "results.json",
    }.items():
        if digest(path) != cfg[key]:
            raise ValueError("Modified source or plan")
    plan = parent.roster(
        ext, json.loads(parent.SPEC.read_bytes()), later=(field / "selection.json",)
    )
    encoder, ancestors, previous, learn, banks, known, receipts, prior_plan = parent.sources(
        root, out
    )
    parents, receipt = parent.load_readers(folder, encoder, ancestors)
    base = parents["airborne"]
    if (
        not isinstance(base, Lift)
        or receipt["windows"] != [len(b.flights) for b in learn]
        or receipts != receipt["receipts"]
        or sum(receipt["windows"][:5]) != 67852
    ):
        raise ValueError("Training data changed")
    if not resume:
        fit(out, learn[:5], encoder, base, receipts)
    arms, lock = load_readers(out, encoder, parents)
    if lock["windows"] != receipt["windows"][:5] or lock["receipts"] != receipts:
        raise ValueError("Unmatched training")
    parent.transfer(root, out, prior_plan, known, banks)
    prior = json.loads((folder / "results.json").read_bytes())
    if any(digest(out / (k + ".json")) != v for k, v in prior["receipts"].items()):
        raise ValueError("Changed evaluation inputs")
    fresh, ledger = cohort(
        field, plan, "transfer", known + [banks["transfer"], banks["departures"]], next_sample=True
    )
    check_history(fresh)
    save(out, "fresh", ledger)
    banks["fresh"] = fresh
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(
        root,
        out,
        banks,
        encoder,
        arms,
        previous,
        names=RULES,
        supplement=supplement,
        include_history=True,
    )
    for k, old in prior["progress"]["scores"].items():
        current = result["progress"]["scores"][k]
        filename = Path("phase") / (k + "-attention.jsonl")
        ref = aligned(folder / filename, old["phase"]["trace"])
        if aligned(out / filename, current["phase"]["trace"], ref) != ref:
            raise ValueError("Phase reference mismatch")
        result["checks"][k] &= all(
            current["joint"][m]["correct"] >= old["airborne"][m]["correct"]
            for m in ("fixed", "adaptive")
        )
    if (
        original != digest(SPEC)
        or original != lock["policy"]
        or json.loads((out / "lock.json").read_bytes()) != lock
        or fingerprint(encoder) != lock["encoder"]
        or fingerprint(arms["phase"]) != previous["weights"]["hashes"]["phase"]
        or any(
            fingerprint(arms[k]) != lock["hashes"][k]
            or digest(out / k / "reader.pt") != lock["models"][k]["sha"]
            for k in RULES
        )
    ):
        raise ValueError("Modified plan or weights")
    save(
        out,
        "results",
        dict(
            **result,
            weights=lock,
            deployed=False,
            moving=previous["moving"],
            overlap=0,
            receipts={**prior["receipts"], "fresh": digest(out / "fresh.json")},
        ),
    )
    rollouts = diagnostics(
        {name: net.motion for name, net in arms.items() if isinstance(net, Retuned)},
        encoder,
        {key: bank.series for key, bank in banks.items()},
    )
    save(out, "rollouts", rollouts)
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, resume=args.resume)
