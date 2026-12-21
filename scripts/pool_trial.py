"""Retrospective test of graded feedback on the locked one-second flight replay."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from itertools import groupby
import numpy as np
import torch

from .dynamics_trial import Bank, Dynamics, data
from .feedback_trial import paired
from .forecast_pool import POLICY, SPEC, replay
from .inertial_stream import Stream, Windows, collect
from .instrument_motion import Forecast, encode
from .instrument_trial import clock, predict, stats
from .motion_experts import qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .transition_trial import record
from .turn_trial import save
from .util_field import motion_keys
from .util_trial import intervals
from .world_adapter import fingerprint


def verify_split(root: Path, groups: dict[str, Stream]) -> dict:
    train, dev, _ = data(root)
    seen = set().union(*(motion_keys(b) for b in train + dev))
    counts = {}
    for k in ("extra", "euroc", "manual", "pattern"):
        g = groups[k]
        keys = motion_keys(Bank(g.data.series, torch.empty(0), g.flights))
        if not keys or seen.intersection(keys):
            raise ValueError("Duplicate motion across evaluation or training partitions")
        counts[k] = len(keys)
        seen.update(keys)
    return dict(nonconstant=counts, overlap=0)


def threshold(m: dict) -> bool:
    a = m["dynamic"]
    return all(s["climbs"] > 0 and qualifies(s) for s in [m["fixed"], a]) and all(
        a["correct"] >= s["correct"] and a["nll"] <= s["nll"]
        for s in [m["fixed"], m["gradient"], m["static"]]
    )


@torch.no_grad()
def evaluate(
    g: Stream, model: Forecast, net: Dynamics, reference: Path, out: Path, k: str, locked: dict
) -> dict:
    w = g.data
    obs = Windows(w.series[:, :21], w.sensor, torch.empty(0))
    # Keep numerical batching invariant to the order and lengths of other sessions.
    forecasts = []
    start = 0
    for _, segment in groupby(g.flights):
        ids = list(segment)
        end = start + len(ids)
        part = Windows(obs.series[start:end], obs.sensor[start:end], obs.rpm)
        forecasts.append(predict(model, encode(part, net), ids))
        start = end
    a, b = (torch.cat(arm) for arm in zip(*forecasts, strict=True))
    h = obs.series[:, :, :3].numpy()
    p, q = a.exp().numpy(), b.numpy()
    pooled = replay(h, p, q, g.flights)
    for n in (len(h) // 2, len(h)):
        check = replay(h[:n], p[:n], q[:n], g.flights[:n])
        if any(not np.array_equal(u[:n], v) for u, v in zip(pooled, check, strict=True)):
            raise ValueError("Noncausal or unstable replay")
    # Only now can we join labels and the prior audit.
    baseline = reference / f"{k}-rotor.jsonl"
    if digest(baseline) != locked["trace"]:
        raise ValueError("Unverified baseline")
    old = list(map(json.loads, baseline.read_bytes().splitlines()))
    before = clock(g)
    for i, (r, ref) in enumerate(zip(before, old, strict=True)):
        if any(r[key] != ref[key] for key in r) or (p[i].argmax(), q[i].argmax()) != (
            ref["fixed"],
            ref["adaptive"],
        ):
            raise ValueError("Changed forecast, feedback or clock")
    paths = directions(w.series[:, 20:, :3].flatten(0, 1)).view(-1, 21)
    now, y = paths[:, 0], paths[:, -1]
    scores = {}
    traces = {}
    for arm, probs in (
        ("fixed", p),
        ("gradient", q),
        ("static", pooled.static),
        ("dynamic", pooled.dynamic),
    ):
        pred = torch.from_numpy(probs.argmax(1))
        rows = [dict(**r, adaptive=int(pred[i])) for i, r in enumerate(before)]
        s = stats(y, now, pred, paths)
        s["nll"] = float(
            -np.log(probs[np.arange(len(h)), y.numpy()].astype(float).clip(min=1e-12)).mean()
        )
        s["gained"] = sum(
            r["adaptive"] == r["actual"] != ref["fixed"] for r, ref in zip(rows, old, strict=True)
        )
        s["lost"] = sum(
            r["adaptive"] != r["actual"] == ref["fixed"] for r, ref in zip(rows, old, strict=True)
        )
        scores[arm] = s
        traces[arm] = rows
    rows = traces["dynamic"]
    for i, r in enumerate(rows):
        r.update(
            fixed=old[i]["fixed"],
            gradient=old[i]["adaptive"],
            static=traces["static"][i]["adaptive"],
            first=old[i]["first"],
            weights=pooled.weights[i].tolist(),
            votes=pooled.votes[i].tolist(),
        )
    meta = dict(
        updates=len(rows) - len(set(g.flights)),
        intervals=intervals(rows),
        paired={arm: paired(traces[arm], rows) for arm in ("fixed", "gradient", "static")},
        anyExpertCorrect=int((pooled.votes == y.numpy()[:, None]).any(1).sum()),
        passes=threshold(scores),
    )
    trace = record(k, "dynamic", out, {"adaptive": scores["dynamic"]}, rows, before)
    return dict(**scores, **meta, trace=trace["trace"])


def run(root: Path, reference: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    if (
        digest(reference / "results.json") != POLICY["reference"]
        or digest(reference / "checkpoints.json") != POLICY["checkpoint_manifest"]
    ):
        raise ValueError("Reference changed")
    info = json.loads((reference / "results.json").read_bytes())
    lock = info["checkpoints"]["rotor"]
    path = reference / "rotor.pt"
    if digest(path) != lock["sha"]:
        raise ValueError("Rotor checkpoint changed")
    net, _ = load_inputs(root)
    model = Forecast("rotor").eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if fingerprint(model) != lock["hash"]:
        raise ValueError("Incorrect rotor weights")
    groups, audit = collect(root)
    if (
        audit != json.loads((reference / "audit.json").read_bytes())
        or digest(reference / "audit.json") != info["audit"]
    ):
        raise ValueError("Changed data")
    split = verify_split(root, groups)
    manual, pattern = groups["manual"], groups["pattern"]
    combined = Windows(*(torch.cat(t) for t in zip(manual.data, pattern.data, strict=True)))
    groups["independent"] = Stream(combined, manual.flights + pattern.flights)
    results = {}
    for k in ("euroc", "manual", "pattern", "independent"):
        results[k] = evaluate(groups[k], model, net, reference, out, k, info["results"][k]["rotor"])
        save(out, "progress", results)
    if (out / "independent-dynamic.jsonl").read_bytes() != (
        out / "manual-dynamic.jsonl"
    ).read_bytes() + (out / "pattern-dynamic.jsonl").read_bytes():
        raise ValueError("Session boundaries affected pooled predictions")
    if fingerprint(model) != lock["hash"] or fingerprint(net) != LATENT:
        raise ValueError("Modified locked weights")
    save(
        out,
        "results",
        dict(
            results=results,
            encoder=LATENT,
            checkpoint=lock,
            policy=digest(SPEC),
            reference=POLICY["reference"],
            split=split,
            retrospective=True,
            passed=all(r["passes"] for r in results.values()),
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reference", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.reference, args.out)
