"""Cross-fit streaming path ranking and compare with frozen one-second forecasts."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .correction_gate import LOCK
from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics
from .feedback_trial import paired
from .mixture_trial import SPEC
from .motion_experts import SOURCES
from .recorded_words import digest
from .stream_rank import Proposals, Ranker, Sample, fit, folds, propose, sample
from .train_flight import directions
from .trajectory_memory import LATENT, check_clock, load_inputs
from .transition_time import correct
from .transition_trial import passes, record, splits
from .turn_trial import save
from .util_field import cohort
from .velocity_mixture import Mixture, batch, probabilities, fit as generate
from .world_adapter import fingerprint

POLICY = SPEC.with_name("stream-rank.json")
ARMS = ("control", "stream")


def generator(folder: Path) -> Mixture:
    index = folder / "checkpoints.json"
    weight = folder / "heading.pt"
    if digest(index) != LOCK:
        raise ValueError("Unregistered proposals")
    info = json.loads(index.read_bytes())["heading"]
    if digest(weight) != info["sha"]:
        raise ValueError("Generator weights changed")
    model = Mixture().eval().requires_grad_(False)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    if fingerprint(model) != info["hash"]:
        raise ValueError("Mismatched generator")
    return model


def subset(bank: Bank, mask: Tensor) -> Bank:
    keys = [k for k, take in zip(bank.flights, mask.tolist(), strict=True) if take]
    return Bank(bank.series[mask], torch.empty(0), keys)


def crossfit(encoder: Dynamics, train: list[Bank], dev: list[Bank], out: Path) -> list[Sample]:
    full = [batch(b, encoder, True) for b in train]
    validation = [batch(b, encoder, True) for b in dev]
    ids = [folds(b.flights) for b in train]
    parts: list[list[Sample]] = [[] for _ in train]
    manifest: dict[str, dict] = {}
    for j in range(4):
        groups = [tuple(t[f != j] for t in ts) for ts, f in zip(full, ids, strict=True)]
        label = f"generator {j+1} of 4"
        net = generate(groups, validation, label)
        key = f"fold-{j}"
        weight = out / (key + ".pt")
        torch.save(net.state_dict(), weight)
        omitted = {}
        for name, b, f, group in zip(SOURCES, train, ids, parts, strict=True):
            hold = subset(b, f == j)
            omitted[name] = dict(flights=sorted(set(hold.flights)), windows=len(hold.flights))
            features = propose(hold, encoder, net, 20 if name == "px4" else 1)
            group.append(sample(features, hold))
        manifest[key] = dict(hash=fingerprint(net), sha=digest(weight), excluded=omitted)
        save(out, "folds", manifest)
    bank = [Sample(*(torch.cat(items) for items in zip(*group, strict=True))) for group in parts]
    for name, b, rank in zip(SOURCES, train, bank, strict=True):
        keys = [f for r in manifest.values() for f in r["excluded"][name]["flights"]]
        if len(keys) != len(set(keys)) or set(keys) != set(b.flights) or len(b.flights) != len(rank.x):
            raise ValueError("Incomplete held-out ranking examples")
    return bank


@torch.no_grad()
def decisions(model: Ranker, p: Proposals, flights: list[str]) -> tuple[Tensor, Tensor]:
    logits = p.logits + model(p.x)
    logp = probabilities(p.paths, logits)[:, -1]
    return logp, correct(logp, p.now, flights)


def evaluate(
    name: str,
    b: Bank,
    encoder: Dynamics,
    gen: Mixture,
    rankers: dict[str, Ranker],
    locks: dict,
    parent: Path,
    out: Path,
    ref: list[dict] | None,
) -> dict:
    prior = json.loads((parent / "results.json").read_bytes())["results"][name]["heading"]
    path = parent / f"{name}-heading.jsonl"
    if digest(path) != prior["trace"]:
        raise ValueError("Prior trace mismatch")
    original = list(map(json.loads, path.read_bytes().splitlines()))
    if ref is None:
        ref = [{k: r[k] for k in ("file", "t", "now", "actual", "feedback")} for r in original]
    masked = b.series.clone()
    masked[:, 21:] = torch.nan
    p = propose(b, encoder, gen, 20)
    stripped = propose(Bank(masked, torch.empty(0), b.flights), encoder, gen, 20)
    if not all(torch.equal(u, v) for u, v in zip(p, stripped, strict=True)):
        raise ValueError("Changed descriptors with future hidden")
    plain = probabilities(p.paths, p.logits)[:, -1]
    base = plain.argmax(1)
    before = correct(plain, p.now, b.flights).argmax(1)
    proposals = directions(p.paths[:, :, -1].flatten(0, 1)).view(-1, 8)
    now = directions(p.now)
    y = directions(b.series[:, -1, :3])
    for i, (row, anchor) in enumerate(zip(original, ref, strict=True)):
        if (anchor["file"], anchor["now"], anchor["actual"]) != (b.flights[i], int(now[i]), int(y[i])):
            raise ValueError("Clock mismatch")
        if anchor["t"] and not torch.equal(p.now[i], b.series[i - 1, -1, :3]):
            raise ValueError("Mismatched prior outcome")
        if (row["fixed"], row["adaptive"], row["proposals"]) != (
            int(base[i]),
            int(before[i]),
            proposals[i].tolist(),
        ):
            raise ValueError("Proposal set changed")
    rows = {}
    scores = {}
    present = (proposals == y[:, None]).any(1)
    for arm in ARMS:
        model = rankers[arm]
        a = decisions(model, p, b.flights)
        repeat = decisions(model, stripped, b.flights)
        if (
            not all(torch.equal(u, v) for u, v in zip(a, repeat, strict=True))
            or fingerprint(model) != locks[arm]["hash"]
        ):
            raise ValueError("Nonrepeatable ranking")
        logp, adapt = a
        fixed, active = logp.argmax(1), adapt.argmax(1)
        miss = active != y
        m = dict(
            fixed=summary(y, now, fixed),
            adaptive=summary(y, now, active),
            nll=float(F.nll_loss(logp, y)),
            selectionMisses=int((miss & present).sum()),
            absentMisses=int((miss & ~present).sum()),
            gained=int(((active == y) & (before != y)).sum()),
            lost=int((miss & (before == y)).sum()),
        )
        trace = [
            dict(
                **r,
                fixed=int(fixed[i]),
                adaptive=int(active[i]),
                present=bool(present[i]),
                logScore=float(logp[i, y[i]]),
            )
            for i, r in enumerate(ref)
        ]
        scores[arm] = record(name, arm, out, m, trace, ref)
        rows[arm] = trace
    ok = passes(scores, name, "stream") and all(
        scores["stream"][k]["correct"] >= prior[k]["correct"] for k in ("fixed", "adaptive")
    )
    return dict(
        **scores,
        baseline=prior,
        paired=paired(rows["control"], rows["stream"]),
        pairedBase=paired(original, rows["stream"]),
        passed=ok,
    )


def run(root: Path, parent: Path, util: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    encoder, known = load_inputs(root)
    gen = generator(parent)
    train, dev, test = splits(root, known)
    groups = crossfit(encoder, train, dev, out)
    validation = [sample(propose(b, encoder, gen, 20), b) for b in dev]
    locks = {}
    rankers = {}
    for arm in ARMS:
        net = fit(groups, validation, arm == "stream")
        weight = out / (arm + ".pt")
        torch.save(net.state_dict(), weight)
        locks[arm] = dict(hash=fingerprint(net), sha=digest(weight))
        rankers[arm] = net
    save(out, "checkpoints", locks)
    field, audit = cohort(root / "external/util-field/poses", train + dev + test)
    if audit != json.loads((util / "audit.json").read_bytes()):
        raise ValueError("Changed transfer cohort")
    results = {}
    for name, b in zip((*SOURCES, "util"), test + [field], strict=True):
        ref = check_clock(root, name, b) if name != "util" else None
        results[name] = evaluate(name, b, encoder, gen, rankers, locks, parent, out, ref)
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(
            results=results,
            checkpoints=locks,
            encoder=LATENT,
            policy=digest(POLICY),
            generator=LOCK,
            folds=digest(out / "folds.json"),
            train=[len(g.x) for g in groups],
            parent=digest(parent / "results.json"),
            audit=digest(util / "audit.json"),
            deployed=False,
            independent=False,
            passed=all(r["passed"] for r in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "util", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.parent, args.util, args.out)
