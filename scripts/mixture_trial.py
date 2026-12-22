"""Evaluate continuous paths on the same one-second decisions, including UTIL."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics
from .feedback_trial import paired
from .motion_experts import SOURCES
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, check_clock, load_inputs
from .transition_time import correct
from .transition_trial import POLICY, passes, record, splits
from .turn_trial import save
from .util_field import cohort
from .velocity_mixture import Inputs, Mixture, batch, encode, fit
from .world_adapter import fingerprint

SPEC = POLICY.with_name("velocity-mixture.json")
ARMS = ("control", "heading")


@torch.no_grad()
def score(net: Mixture, signals: Inputs, b: Bank) -> tuple[dict, list[dict]]:
    preds = net(*signals)
    recent = signals.now
    now = directions(recent)
    logp = preds.logp[:, -1]
    online = correct(logp, recent, b.flights)
    fixed, adaptive = logp.argmax(1), online.argmax(1)
    target = b.series[:, -1, :3]
    y = directions(target)
    paths = preds.paths[:, :, -1]
    proposed = directions(paths.flatten(0, 1)).view(len(y), -1)
    present = (proposed == y[:, None]).any(1)
    expected = (paths * preds.weights.softmax(1)[:, :, None]).sum(1)
    sq = (expected - target).square().sum(1)
    nll = F.nll_loss(logp, y, reduction="none")
    rows = []
    ticks: dict[str, int] = {}
    for i, key in enumerate(b.flights):
        t = ticks.get(key, 0)
        if t and (b.flights[i - 1] != key or not torch.equal(recent[i], target[i - 1])):
            raise ValueError("Feedback mismatch")
        rows.append(
            dict(
                file=key,
                t=t,
                feedback=t - 1 if t else None,
                actual=int(y[i]),
                now=int(now[i]),
                fixed=int(fixed[i]),
                adaptive=int(adaptive[i]),
                proposals=proposed[i].tolist(),
                squaredError=float(sq[i]),
                nll=float(nll[i]),
            )
        )
        ticks[key] = t + 1
    return (
        dict(
            fixed=summary(y, now, fixed),
            adaptive=summary(y, now, adaptive),
            present=int(present.sum()),
            changedPresent=int((present & (now != y)).sum()),
            climbsPresent=int((present & (y == 3)).sum()),
            rmse=float(sq.mean().sqrt()),
            nll=float(nll.mean()),
            updates=len(rows) - len(ticks),
        ),
        rows,
    )


def evaluate(
    name: str,
    b: Bank,
    encoder: Dynamics,
    models: dict[str, Mixture],
    locks: dict,
    out: Path,
    reference: list[dict],
) -> dict:
    hidden = b.series.clone()
    hidden[:, 21:] = torch.nan
    rows = {}
    scores = {}
    for arm in ARMS:
        net = models[arm]
        signals = encode(b, encoder, arm == "heading")
        masked = encode(Bank(hidden, torch.empty(0), b.flights), encoder, arm == "heading")
        if not all(torch.equal(u, v) for u, v in zip(signals, masked, strict=True)):
            raise ValueError("Future data entered motion input")
        m, r = score(net, signals, b)
        if (m, r) != score(net, masked, b) or fingerprint(net) != locks[arm]["hash"]:
            raise ValueError("Nonrepeatable replay")
        scores[arm] = record(name, arm, out, m, r, reference)
        rows[arm] = r
    return dict(
        **scores, paired=paired(rows["control"], rows["heading"]), passed=passes(scores, name, "heading")
    )


def run(root: Path, util: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    encoder, known = load_inputs(root)
    training, dev, test = splits(root, known)
    models = {}
    locks = {}
    for arm in ARMS:
        train_groups = [batch(b, encoder, arm == "heading") for b in training]
        validation = [batch(b, encoder, arm == "heading") for b in dev]
        net = fit(train_groups, validation, arm)
        weight = out / f"{arm}.pt"
        torch.save(net.state_dict(), weight)
        locks[arm] = dict(hash=fingerprint(net), sha=digest(weight))
        models[arm] = net
    save(out, "checkpoints", locks)
    field, audit = cohort(root / "external/util-field/poses", training + dev + test)
    if audit != json.loads((util / "audit.json").read_bytes()):
        raise ValueError("Independent flight files changed")
    trace = util / "util-control.jsonl"
    if (
        digest(trace)
        != json.loads((util / "results.json").read_bytes())["results"]["util"]["control"]["trace"]
    ):
        raise ValueError("Prior decisions changed")
    refs = [
        {k: r[k] for k in ("file", "t", "now", "actual", "feedback")}
        for r in map(json.loads, trace.read_bytes().splitlines())
    ]
    results = {}
    for name, b in zip((*SOURCES, "util"), [*test, field], strict=True):
        ref = refs if name == "util" else check_clock(root, name, b)
        results[name] = evaluate(name, b, encoder, models, locks, out, ref)
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(
            policy=digest(SPEC),
            encoder=LATENT,
            results=results,
            checkpoints=locks,
            audit=digest(util / "audit.json"),
            train=[len(b.flights) for b in training],
            independent=False,
            deployed=False,
            passed=all(v["passed"] for v in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("util", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.util, args.out)
