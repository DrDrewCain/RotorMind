"""Test two causal residual updates on previously studied flights."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from .body_attitude import report_scores
from .feedback_trial import paired
from .flight_balance import Readout, SPEC
from .flight_dynamics import Dynamics
from .inertial_stream import Stream, collect
from .instrument_motion import Forecast, encode
from .kios_field import cohort, independent_pass
from .kios_trial import load_models
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .transition_time import correct
from .turn_trial import save
from .update_trial import Forecasts, checked_forecasts, passes
from .world_adapter import fingerprint


@torch.no_grad()
def predict(stream: Stream, net: Dynamics, model: Forecast) -> Forecasts:
    x = encode(stream.data, net)
    logits = model(x).logits
    gradient = correct(logits[:, -1].log_softmax(1), x.now, stream.flights).argmax(1)
    heads = logits.argmax(2)
    p = logits.softmax(2).numpy()
    h = stream.data.series[:, :21].numpy()
    predictions = []
    for i, name in enumerate(stream.flights):
        if i == 0 or stream.flights[i - 1] != name:
            learner = Readout()
            start = i
        predictions.append(learner.issue(i - start, h[i], p[i]))
    return {
        arm: (heads, gradient, y)
        for arm, y in zip(("uniform", "balanced"), torch.tensor(predictions).T, strict=True)
    }


def evaluate(key: str, g: Stream, net: Dynamics, model: Forecast, prior: Path, out: Path) -> dict:
    if digest(prior / "results.json") != json.loads(SPEC.read_bytes())[key]:
        raise ValueError("Changed reference")
    previous = json.loads((prior / "results.json").read_bytes())["results"]
    if key == "euroc":
        previous = previous[key]
    before, forecasts = checked_forecasts(g, lambda stream: predict(stream, net, model))
    scores, rows = report_scores(g, forecasts, key, out, before)
    trace = prior / (key + "-rollout.jsonl")
    if digest(trace) != previous["rollout"]["trace"]:
        raise ValueError("Changed decision log")
    old = list(map(json.loads, trace.read_bytes().splitlines()))
    for a, b in zip(old, rows["balanced"], strict=True):
        if any(a[k] != b[k] for k in a if k != "adaptive"):
            raise ValueError("Mismatched reference")
    candidate = scores["balanced"]
    scores["paired"] = {
        k: paired(r, rows["balanced"]) for k, r in (("uniform", rows["uniform"]), ("pooled", old))
    }
    scores["pooled"] = previous["rollout"]
    comparison = dict(previous, rollout=candidate)
    gate = (
        passes(dict(comparison, learned=candidate), original=True)
        if key == "euroc"
        else independent_pass(
            comparison,
            len({x["file"].split("/")[0] for x in before}),
            len({x["actual"] for x in before}),
        )
    )
    scores["passed"] = gate and all(
        candidate["adaptive"]["correct"] >= scores[a]["adaptive"]["correct"]
        and candidate["adaptive"]["changed"]["correct"]
        >= scores[a]["adaptive"]["changed"]["correct"]
        for a in ("uniform", "pooled")
    )
    return scores


def run(root: Path, training: Path, rotor: Path, kios: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    net, _ = load_inputs(root)
    models, locks = load_models(training, rotor)
    model = models["rollout"]
    groups, audit = collect(root)
    if audit != json.loads((training / "training.json").read_bytes())["sources"]:
        raise ValueError("Changed sources")
    results = {
        "euroc": evaluate("euroc", groups["euroc"], net, model, training / "evaluation", out)
    }
    save(out, "progress", results)
    group, inputs = cohort(root)
    if inputs != json.loads((kios / "audit.json").read_bytes()):
        raise ValueError("Changed KIOS data")
    results["kios"] = evaluate("kios", group, net, model, kios, out)
    if (
        digest(SPEC) != policy
        or fingerprint(net) != LATENT
        or fingerprint(model) != locks["models"]["rollout"]["hash"]
    ):
        raise ValueError("Changed network or protocol")
    save(
        out,
        "results",
        dict(
            results=results,
            policy=policy,
            checkpoints=locks,
            passed=all(r["passed"] for r in results.values()),
            retrospective=True,
            independent=False,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "kios", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.training, args.rotor, args.kios, args.out)
