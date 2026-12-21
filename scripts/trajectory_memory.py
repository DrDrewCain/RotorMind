"""Evaluate route-free local regression in observed and learned motion spaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .dynamics_trial import Bank, Dynamics, POLICY, data, start
from .flight_dynamics import velocity_metrics
from .flight_recall import report
from .freestyle_replay import CHECKPOINT
from .motion_experts import SOURCES, qualifies
from .recorded_words import digest
from .tii_dynamics import collect
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

PLAN = POLICY.with_name("trajectory-memory.json")
LATENT = "ed803184b571d69ce0418b54cfeecf5071ab7df614c0618c9db4134e9a2c24ab"
K = 48


def profile(h: Tensor, z: Tensor, n: int) -> tuple[Tensor, Tensor]:
    """Balance the feature blocks using training data only."""
    if (
        h.shape[1:] != (21, 6)
        or z.shape != (len(h), 64)
        or not K <= n < len(h)
        or not torch.isfinite(h).all()
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Expected one second of finite motion and a matched latent")

    def scaled(x: Tensor) -> Tensor:
        x = x.flatten(1)
        x = x - x[:n].mean(0)
        return x / x[:n].square().sum(1).mean().sqrt().clamp_min(1e-5)

    v = h[:, :, :3]
    acc = (v[:, 4::4] - v[:, :-4:4]) * 5
    state = torch.cat(
        [scaled(v[:, -1]) * 2, scaled(v[:, ::4]), scaled(acc) * 0.5, scaled(h[:, ::4, 3:])], 1
    )
    return state, torch.cat([state, scaled(z) * 2], 1)


def estimate(dist: Tensor, y: Tensor) -> Tensor:
    d, ids = dist.topk(K, largest=False)
    weights = (-d / d[:, 7:8].clamp_min(1e-7)).softmax(1)
    return (weights[..., None] * y[ids]).sum(1)


def replay(
    x: Tensor, y: Tensor, q: Tensor, now: Tensor, target: Tensor, flights: list[str]
) -> tuple[Tensor, Tensor]:
    """Each test flight starts cold. Reveal only the previous, now observed outcome."""
    if (
        len(x) < K
        or y.shape != (len(x), 3)
        or len(flights) != len(q)
        or now.shape != (len(q), 3)
        or target.shape != now.shape
    ):
        raise ValueError("Inconsistent motion banks")
    fixed, online = torch.empty_like(now), torch.empty_like(now)
    for name in sorted(set(flights)):
        idx = torch.tensor([i for i, k in enumerate(flights) if k == name])
        if not torch.equal(now[idx[1:]], target[idx[:-1]]):
            raise ValueError("Unconfirmed previous outcome")
        query = q[idx]
        dist = torch.cdist(query, x).square()
        fixed[idx] = estimate(dist, y)
        online[idx[0]] = fixed[idx[0]]
        # Only training neighbours in the top K can survive adding new candidates.
        nearest, ids = dist.topk(K, largest=False)
        for j in range(1, len(idx)):
            past = (query[:j] - query[j]).square().sum(1)
            distances = torch.cat([nearest[j], past])[None]
            # Use observed velocities, never the future labels supplied for scoring.
            values = torch.cat([y[ids[j]], now[idx[1 : j + 1]]])
            online[idx[j]] = estimate(distances, values)[0]
    return fixed, online


def check_clock(root: Path, name: str, b: Bank) -> list[dict]:
    path = root / "experts-01" / (name + "-latent.jsonl")
    reference = [json.loads(line) for line in path.read_text().splitlines()]
    records = {(r["file"], r["t"]): r for r in reference}
    counts: dict[str, int] = {}
    current = directions(b.series[:, 20, :3])
    target = directions(b.series[:, -1, :3])
    trace = []
    for i, key in enumerate(b.flights):
        t = counts.get(key, 0)
        prior = records[key, t]
        if (prior["now"], prior["actual"]) != (int(current[i]), int(target[i])):
            raise ValueError("Changed evaluation target")
        trace.append(
            dict(file=key, t=t, now=int(current[i]), actual=int(target[i]), feedback=t - 1 if t else None)
        )
        counts[key] = t + 1
    if len(trace) != len(records) or len(records) != len(reference):
        raise ValueError("Changed forecast count")
    return trace


@torch.no_grad()
def evaluate(root: Path, out: Path, name: str, train: Bank, b: Bank, net: Dynamics) -> dict:
    if set(train.flights) & set(b.flights):
        raise ValueError("Overlapping flights")
    trace = check_clock(root, name, b)
    n = len(train.flights)
    h = torch.cat([v.series[:, :21] for v in (train, b)])
    z = torch.cat([start(net, v) for v in (train, b)])
    now = b.series[:, 20, :3]
    target = b.series[:, -1, :3]
    result: dict = dict(
        training=n,
        forecasts=len(trace),
        updates=len(trace) - len(set(b.flights)),
        persistence=velocity_metrics(now, target, now),
    )
    for method, features in zip(("observed", "latent"), profile(h, z, n), strict=True):
        args = (features[:n], train.series[:, -1, :3], features[n:], now, target, b.flights)
        pair = replay(*args)
        repeat = replay(*args)
        scores = {}
        for label, pred, again in zip(("fixed", "adaptive"), pair, repeat, strict=True):
            if not torch.equal(pred, again) or not torch.isfinite(pred).all():
                raise ValueError("Invalid replay")
            scores[label] = velocity_metrics(now, target, pred)
            for row, v, c in zip(trace, pred, directions(pred), strict=True):
                row[method + "_" + label] = dict(velocity=v.tolist(), direction=int(c))
        result[method] = scores
    result["passed"] = all(m["climbs"] > 0 and qualifies(m) for m in result["latent"].values())
    path = out / (name + ".jsonl")
    with path.open("x") as f:
        for row in trace:
            print(json.dumps(row, allow_nan=False), file=f)
    result["trace"] = digest(path)
    return result


def load_inputs(root: Path) -> tuple[Dynamics, dict[str, str]]:
    base = root / "dynamics-01"
    info = json.loads((base / "selection.json").read_bytes())
    model = base / "dynamics.pt"
    registry = root / "centered-run-183/motion.pt"
    if info["policy"] != digest(POLICY) or digest(model) != info["sha"] or digest(registry) != CHECKPOINT:
        raise ValueError("Mismatched motion inputs")
    net = Dynamics().eval().requires_grad_(False)
    net.load_state_dict(torch.load(model, weights_only=True, map_location="cpu"))
    if fingerprint(net) != LATENT:
        raise ValueError("Unpinned representation")
    known = torch.load(registry, map_location="cpu", weights_only=True)["hashes"]
    return net, known


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    net, known = load_inputs(root)
    train, _, test = data(root)
    for group in SOURCES[2:]:
        t, _, b, _ = collect(root, known, group)
        train.append(t)
        test.append(b)
    if [len(r.flights) for r in test] != [448, 3630, 180, 468]:
        raise ValueError("Unexpected benchmark size")
    results = {}
    for name, t, b in zip(SOURCES, train, test, strict=True):
        results[name] = evaluate(root, out, name, t, b, net)
        stats = results[name]["latent"]["adaptive"]
        report(dataset=name, n=stats["n"], accuracy=stats["accuracy"], changed=stats["changed"])
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(policy=digest(PLAN), encoder=LATENT, results=results, independent=False, deployed=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
