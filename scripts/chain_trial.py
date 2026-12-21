"""Train direction transitions and evaluate the frozen and adaptive choices."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from torch import Tensor
from torch.nn import functional as F

from .chain_data import sources
from .diagnose_recorded import summary
from .direction_chain import ARMS, Chain, fit, observe, sample
from .dynamics_trial import Bank, Dynamics
from .feedback_trial import paired
from .motion_experts import SOURCES, qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, check_clock, load_inputs
from .transition_time import correct
from .transition_trial import POLICY, record, splits
from .turn_trial import save
from .util_field import cohort
from .util_trial import intervals
from .world_adapter import fingerprint


SPEC = POLICY.with_name("direction-chain.json")


@torch.no_grad()
def predict(net: Chain, x: Tensor, ids: Tensor, v: Tensor, flights: list[str]) -> tuple[Tensor, Tensor]:
    logp = net(x, ids, v).prob[:, -1].clamp_min(1e-12).log()
    return logp, correct(logp, v, flights)


def passes(results: dict, name: str, support: list[int], ci: dict, n: int) -> bool:
    for mode in ("fixed", "adaptive"):
        m = results["expanded"][mode]
        if min(m["climbs"], m["changed"]["n"]) <= 0 or not qualifies(m):
            return False
        if m["correct"] < max(
            results["chain"][mode]["correct"],
            results["direct"][mode]["correct"],
            249 if name == "euroc" else 0,
        ):
            return False
        if name == "phantom" and (n < 30 or m["n"] < 1000 or min(support) <= 0 or ci[mode][0] < 0.90):
            return False
    return True


def evaluate(
    name: str,
    b: Bank,
    encoder: Dynamics,
    models: dict[str, Chain],
    locks: dict,
    out: Path,
    reference: list[dict] | None,
) -> dict:
    x, ids = observe(b, encoder)
    hidden = b.series.clone()
    hidden[:, 21:] = torch.nan
    u, other = observe(Bank(hidden, torch.empty(0), b.flights), encoder)
    if not torch.equal(x, u) or not torch.equal(ids, other):
        raise ValueError("Future observation changed encoder output")
    v = b.series[:, 20, :3]
    now = directions(v)
    actual = directions(b.series[:, -1, :3])
    ticks: dict[str, int] = {}
    anchors = []
    for i, k in enumerate(b.flights):
        t = ticks.get(k, 0)
        if t and (b.flights[i - 1] != k or not torch.equal(v[i], b.series[i - 1, -1, :3])):
            raise ValueError("Incorrect feedback clock")
        anchors.append(
            dict(file=k, t=t, feedback=t - 1 if t else None, now=int(now[i]), actual=int(actual[i]))
        )
        ticks[k] = t + 1
    rows = {}
    results = {}
    for arm in ARMS:
        model = models[arm]
        a = predict(model, x, ids, v, b.flights)
        check = predict(model, u, other, hidden[:, 20, :3], b.flights)
        if (
            not all(torch.equal(p, q) for p, q in zip(a, check, strict=True))
            or fingerprint(model) != locks[arm]["hash"]
        ):
            raise ValueError("Nonrepeatable replay")
        logp, online = a
        fixed, active = logp.argmax(1), online.argmax(1)
        trace = [
            dict(**r, fixed=int(fixed[i]), adaptive=int(active[i]), logScore=float(logp[i, actual[i]]))
            for i, r in enumerate(anchors)
        ]
        m = dict(
            fixed=summary(actual, now, fixed),
            adaptive=summary(actual, now, active),
            nll=float(F.nll_loss(logp, actual)),
            updates=len(trace) - len(ticks),
        )
        results[arm] = record(name, arm, out, m, trace, reference)
        rows[arm] = trace
    hist = torch.bincount(actual, minlength=7).tolist()
    ci = intervals(rows["expanded"])
    count = len({k.partition("/")[0] for k in ticks})
    return dict(
        **results,
        support=hist,
        intervals=ci,
        flights=count,
        architecture=paired(rows["direct"], rows["chain"]),
        data=paired(rows["chain"], rows["expanded"]),
        passed=passes(results, name, hist, ci, count),
    )


def run(root: Path, util: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    encoder, known = load_inputs(root)
    train, dev, test = splits(root, known)
    field, review = cohort(root / "external/util-field/poses", train + dev + test)
    if review != json.loads((util / "audit.json").read_bytes()):
        raise ValueError("Changed UTIL cohort")
    prior = util / "util-control.jsonl"
    if (
        digest(prior)
        != json.loads((util / "results.json").read_bytes())["results"]["util"]["control"]["trace"]
    ):
        raise ValueError("UTIL trace changed")
    ref = [
        {k: r[k] for k in ("file", "t", "now", "actual", "feedback")}
        for r in map(json.loads, prior.read_bytes().splitlines())
    ]
    extra, melon, phantom, receipt = sources(root / "external", train + dev + test + [field])
    save(out, "audit", receipt)
    groups = [sample(b, encoder) for b in train + [extra]]
    validation = [sample(b, encoder) for b in dev]
    locks = {}
    models = {}
    for arm in ARMS:
        model = fit(groups, validation, arm)
        weight = out / (arm + ".pt")
        torch.save(model.state_dict(), weight)
        models[arm] = model
        locks[arm] = dict(hash=fingerprint(model), sha=digest(weight))
    save(out, "checkpoints", locks)
    result = {}
    for name, b in zip(
        (*SOURCES, "util", "melon", "phantom"), test + [field, melon, phantom], strict=True
    ):
        reference = check_clock(root, name, b) if name in SOURCES else ref if name == "util" else None
        result[name] = evaluate(name, b, encoder, models, locks, out, reference)
        save(out, "progress", result)
    save(
        out,
        "results",
        dict(
            results=result,
            checkpoints=locks,
            policy=digest(SPEC),
            encoder=LATENT,
            audit=digest(out / "audit.json"),
            train=[len(t.x) for t in groups],
            newTests=["melon", "phantom"],
            primaryIndependent="phantom",
            deployed=False,
            passed=all(r["passed"] for r in result.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "util", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.util, args.out)
