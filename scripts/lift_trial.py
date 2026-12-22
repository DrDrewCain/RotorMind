"""Measure the effect of pre-liftoff motion and per-event training weights."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import revisit_trial as parent
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_lift import Lift, RULES, SPATIAL, cluster_weights, inputs, supplement
from .harmonic_flight import Harmonic
from .harmonic_trial import features
from .motion_experts import SOURCES
from .public_flight import cohort, selection
from .public_trial import check_history
from .recorded_words import digest
from .revision_trial import Examples, optimize, recordings, replay, restore, SPEC as REVISION
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = parent.SPEC.with_name("flight-lift.json")
SEED = 7154


def cost(mode: str, net: nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    y = batch.logits[:, -1] + net(batch.inputs).squeeze(-1)
    losses = F.cross_entropy(y, batch.outcome, reduction="none")
    weights = batch.later if mode == "event" else torch.ones_like(losses)
    return y[:, None], (weights * losses).sum() / weights.sum()


@torch.no_grad()
def prepare(b: Bank, hop: int, encoder: Dynamics, spatial: Harmonic) -> tuple[Examples, dict]:
    history = Bank(b.series[:, :21], torch.empty(0), b.flights)
    x, route, wave = features(history, encoder, hop)
    extra = supplement(history.series[:, :, :3], b.flights, hop)
    obs = torch.cat([x, wave.flatten(1), extra], 1)
    prior = torch.cat(
        [
            spatial(p[:, :SPATIAL], r)[0]
            for p, r in zip(obs.split(512), route.split(512), strict=True)
        ]
    )
    target = directions(b.series[:, -1, :3])
    active = (target == 3) & (directions(b.series[:, 20, :3]) != 3)
    weights, n = cluster_weights(active, b.flights, hop)
    quiet = history.series[:, :, :3].norm(dim=-1).amax(1) <= 0.05
    empty = torch.empty(len(target), 0)
    return Examples(inputs(obs, prior), prior, target, weights, empty, empty.bool()), dict(
        windows=len(target),
        positive=int(active.sum()),
        clusters=n,
        still=int(quiet.sum()),
        stillClimb=int((quiet & active).sum()),
    )


def student(spatial: Harmonic) -> Lift:
    model = Lift().requires_grad_(False).eval()
    model.load_state_dict({**model.state_dict(), **spatial.state_dict()})
    return model


def fit(out: Path, learn: list[Bank], encoder: Dynamics, spatial: Harmonic, receipts: dict) -> None:
    batches = []
    stats = {}
    for k, b, hop in zip(
        (*SOURCES, "airborne", "armed"), learn, (1, 20, 1, 1, 20, 20), strict=True
    ):
        progress(out, stage="Encoding", source=k, n=len(b.flights))
        batch, stats[k] = prepare(b, hop, encoder, spatial)
        batches.append(batch)
    models = {}
    hashes = {}
    (out / "phase").mkdir()
    for name in RULES:
        (out / name).mkdir()
        torch.manual_seed(SEED)
        model = student(spatial)
        train = batches[:4] + [batches[4 if name == "airborne" else 5]]
        models[name] = optimize(out, name, model.lift, train, SEED, "lift.pt", cost)
        hashes[name] = fingerprint(model)
    if (
        len({m["initial"] for m in models.values()}) != 1
        or models["armed"]["draws"] != models["event"]["draws"]
    ):
        raise ValueError("Inconsistent matched training")
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            encoder=fingerprint(encoder),
            parent=fingerprint(spatial),
            models=models,
            training=stats,
            hashes=hashes,
            receipts=receipts,
            windows=[len(b.flights) for b in learn],
        ),
    )


def load_readers(
    out: Path, encoder: Dynamics, parents: dict[str, Harmonic]
) -> tuple[dict[str, Harmonic], dict]:
    lock = json.loads((out / "lock.json").read_bytes())
    if (
        lock["policy"] != digest(SPEC)
        or lock["parent"] != fingerprint(parents["spatial"])
        or lock["encoder"] != fingerprint(encoder)
        or set(lock["models"]) != set(RULES)
    ):
        raise ValueError("Changed encoder or parent")
    arms = {"phase": parents["phase"]}
    for name in RULES:
        path = out / name / "lift.pt"
        meta = lock["models"][name]
        if digest(path) != meta["sha"]:
            raise ValueError("Unexpected reader checkpoint")
        net = student(parents["spatial"])
        net.lift.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net.lift) != meta["rank"] or fingerprint(net) != lock["hashes"][name]:
            raise ValueError("Reader mismatch")
        arms[name] = net
    return arms, lock


def roster(
    ext: Path, cfg: dict, *, later: tuple[Path, ...] = (), position_tail: Path | None = None
) -> list[dict]:
    for k in ("selection", "train", "protocol"):
        if digest(ext / "lift41" / (k + ".json")) != cfg[k]:
            raise ValueError("Modified reservation")
    return selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=tuple(
            ext / k / "selection.json"
            for k in (
                "force30",
                "compass32",
                "harmonic36",
                "lead37",
                "switch39",
                "revisit40",
                "lift41",
            )
        )
        + later,
        training_tail=ext / "lift41/train.json",
        position_tail=position_tail,
    )


def training_data(ext: Path, out: Path, known: list[Bank]) -> tuple[list[Bank], dict]:
    banks = []
    receipts = {}
    for ground, label in ((False, "airborne"), (True, "armed")):
        parts: list[Bank] = []
        for name in ("px4open23", "vibration26", "lift41"):
            folder = ext / name
            plan = json.loads(
                (folder / ("train.json" if name == "lift41" else "selection.json")).read_bytes()
            )
            b, meta = cohort(
                folder,
                plan,
                "train",
                known + parts,
                training_extension=name != "px4open23",
                include_ground=ground,
            )
            check_history(b)
            key = label + "-" + name
            save(out, key, meta)
            receipts[key] = digest(out / (key + ".json"))
            parts.append(b)
        banks.append(
            Bank(
                torch.cat([b.series for b in parts]),
                torch.empty(0),
                [f for b in parts for f in b.flights],
            )
        )
    return banks, receipts


def sources(
    root: Path, out: Path
) -> tuple[
    Dynamics, dict[str, Harmonic], dict, list[Bank], dict[str, Bank], list[Bank], dict, list[dict]
]:
    progress(out, stage="Checking sources")
    cfg = json.loads(SPEC.read_bytes())
    folder = root / "revisit40-01"
    if (
        digest(parent.SPEC) != cfg["policy"]
        or digest(folder / "lock.json") != cfg["reference"]
        or digest(folder / "results.json") != cfg["traces"]
    ):
        raise ValueError("Previous trial changed")
    prior = json.loads((folder / "results.json").read_bytes())
    ext = root / "external"
    plan = roster(ext, cfg)
    encoder, _, phase, previous = restore(root, json.loads(REVISION.read_bytes()))
    parents, _ = parent.load_readers(folder, encoder, phase)
    learn, banks, known = recordings(root, out, previous, include_px4=True)
    history = parent.field_history(
        root,
        out,
        known,
        json.loads(parent.SPEC.read_bytes()),
        previous,
        json.loads((root / "switch39-01/results.json").read_bytes()),
    )
    if any(digest(out / (k + ".json")) != v for k, v in prior["receipts"].items()):
        raise ValueError("Changed previous receipts")
    # These earlier training groups are also present in the historical overlap bank.
    # Only remove whole groups of explicitly reserved training aircraft.
    from hashlib import sha256

    reserved = {
        sha256(p["log_id"].encode()).hexdigest()[:16]
        for g in ("px4open23", "vibration26")
        for p in json.loads((ext / g / "selection.json").read_bytes())
        if p["partition"] == "train"
    }
    held = [b for b in history if not {f.split("/")[0] for f in b.flights} <= reserved]
    added, receipts = training_data(ext, out, known + held)
    learn.extend(added)
    return encoder, parents, previous, learn, banks, known + history + added, receipts, plan


def transfer(
    root: Path, out: Path, plan: list[dict], known: list[Bank], banks: dict[str, Bank]
) -> None:
    progress(out, stage="Checking new aircraft")
    for key, ground in (("transfer", False), ("departures", True)):
        b, ledger = cohort(
            root / "external/lift41",
            plan,
            "transfer",
            known,
            next_sample=True,
            include_ground=ground,
        )
        check_history(b)
        save(out, "lift41" if not ground else key, ledger)
        banks[key] = b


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
    encoder, parents, previous, learn, banks, known, receipts, plan = sources(root, out)
    folder = root / "revisit40-01"
    prior = json.loads((folder / "results.json").read_bytes())
    if not resume:
        fit(out, learn, encoder, parents["spatial"], receipts)
    arms, lock = load_readers(out, encoder, parents)
    if lock["windows"] != [len(b.flights) for b in learn] or lock["receipts"] != receipts:
        raise ValueError("Modified training logs")
    transfer(root, out, plan, known, banks)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(root, out, banks, encoder, arms, previous, names=RULES, supplement=supplement)
    for k in banks:
        if k in ("transfer", "departures"):
            continue
        filename = Path("phase") / (k + "-attention.jsonl")
        old = prior["progress"]["scores"][k]
        current = result["progress"]["scores"][k]
        ref = aligned(folder / filename, old["phase"]["trace"])
        if aligned(out / filename, current["phase"]["trace"], ref) != ref:
            raise ValueError("Mismatched phase reference")
        result["checks"][k] &= all(
            current["event"][mode]["correct"] >= old["spatial"][mode]["correct"]
            for mode in ("fixed", "adaptive")
        )
    if (
        digest(SPEC) != original
        or original != lock["policy"]
        or json.loads((out / "lock.json").read_bytes()) != lock
        or fingerprint(encoder) != lock["encoder"]
        or fingerprint(arms["phase"]) != previous["weights"]["hashes"]["phase"]
        or any(
            fingerprint(arms[k]) != lock["hashes"][k]
            or digest(out / k / "lift.pt") != lock["models"][k]["sha"]
            for k in RULES
        )
    ):
        raise ValueError("Modified models or plan during replay")
    receipts.update(
        {k: digest(out / (k + ".json")) for k in (*prior["receipts"], "lift41", "departures")}
    )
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
