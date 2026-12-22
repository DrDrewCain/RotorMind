"""Compare velocity alone with velocity relative to a body-attached reference."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .dynamics_trial import Dynamics
from .feedback_trial import paired
from .forecast_pool import replay
from .inertial_stream import Stream, Windows, collect
from .instrument_motion import AXES, Forecast, Signals, encode, fit
from .instrument_trial import clock, stats
from .motion_experts import qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .transition_time import correct
from .transition_trial import record
from .turn_trial import save
from .util_trial import intervals
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/body-attitude.json"


def orientation(w: Windows) -> Tensor:
    """Project velocity and relative yaw onto each candidate direction at 10 Hz."""
    if w.sensor.shape != (len(w.series), 20, 15) or not w.sensor.isfinite().all():
        raise ValueError("Missing body axis")
    axis = w.sensor[:, :, 12:]
    up = AXES[3]
    flat = axis - axis[:, :, 1:2] * up
    unit = flat / flat.norm(dim=2, keepdim=True).clamp_min(0.1)
    side = torch.linalg.cross(unit, up.expand_as(unit))
    f = unit[:, 1::2]
    s = side[:, 1::2]
    vel = w.series[:, 2:21:2, :3]
    yaw = (unit[:, ::2] * s).sum(2, keepdim=True) * 20
    along = (vel * f).sum(2, keepdim=True)
    across = (vel * s).sum(2, keepdim=True)
    features = torch.cat([f, s, along * f, across * s, yaw * f, yaw * s], 1)
    return (features @ AXES.T).transpose(1, 2).asinh()


def inputs(w: Windows, net: Dynamics, measured: bool) -> Signals:
    base = encode(w._replace(sensor=w.sensor[:, :, :12]), net)
    extra = orientation(w) if measured else w.series.new_zeros(len(w.series), 7, 60)
    return base._replace(motion=torch.cat([base.motion, extra], 2))


@torch.no_grad()
def forecast(
    g: Stream, net: Dynamics, model: Forecast, measured: bool
) -> tuple[Tensor, Tensor, Tensor]:
    x = inputs(g.data, net, measured)
    return pooled_forecast(g, x, model)


@torch.no_grad()
def pooled_forecast(g: Stream, x: Signals, model: Forecast) -> tuple[Tensor, Tensor, Tensor]:
    return pooled_logits(g, x, model(x).logits)


@torch.no_grad()
def pooled_logits(g: Stream, x: Signals, logits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    fixed = logits[:, -1].log_softmax(1)
    online = correct(fixed, x.now, g.flights)
    output = replay(
        g.data.series[:, :21, :3].numpy(), fixed.exp().numpy(), online.numpy(), g.flights
    )
    return logits.argmax(2), online.argmax(1), torch.from_numpy(output.dynamic.argmax(1))


def passes(candidate: dict, control: dict, reference: dict) -> bool:
    for mode, original in (("fixed", "fixed"), ("adaptive", "dynamic")):
        score = candidate[mode]
        if (
            score["climbs"] <= 0
            or not qualifies(score)
            or score["correct"] < max(control[mode]["correct"], reference[original]["correct"])
        ):
            return False
    return True


def evaluate(
    g: Stream,
    net: Dynamics,
    models: dict[str, Forecast],
    locks: dict,
    key: str,
    out: Path,
    pool: Path,
    ref: dict,
) -> dict:
    forecasts = {}
    w = g.data
    # Check that removing privileged inputs and the entire future has no effect.
    for label, model in models.items():
        forecasted = forecast(g, net, model, label == "attitude")
        stripped = Stream(Windows(w.series[:, :21], w.sensor, torch.empty(0)), g.flights)
        again = forecast(stripped, net, model, label == "attitude")
        if (
            any(not torch.equal(a, b) for a, b in zip(forecasted, again, strict=True))
            or fingerprint(model) != locks[label]["hash"]
        ):
            raise ValueError("Forecast changed during masked replay")
        forecasts[label] = forecasted
    return compare(g, forecasts, key, out, pool, ref, "attitude")


def compare(
    g: Stream,
    forecasts: dict[str, tuple[Tensor, Tensor, Tensor]],
    key: str,
    out: Path,
    pool: Path,
    ref: dict,
    primary: str,
) -> dict:
    prior = pool / f"{key}-dynamic.jsonl"
    if digest(prior) != ref["trace"]:
        raise ValueError("Unverified reference trace")
    base = list(map(json.loads, prior.read_bytes().splitlines()))
    before = clock(g)
    for r, orig in zip(before, base, strict=True):
        if any(r[k] != orig[k] for k in r):
            raise ValueError("Changed forecast clock")
    results, traces = report_scores(g, forecasts, key, out, before)
    if any(x["first"] != y["first"] for x, y in zip(traces[primary], base, strict=True)):
        raise ValueError("Changed transition clock")
    return dict(
        **results,
        paired=paired(traces["control"], traces[primary]),
        versusPool=paired(base, traces[primary]),
        passed=all(passes(results[primary], results[k], ref) for k in results if k != primary),
    )


def report_scores(
    g: Stream,
    forecasts: dict[str, tuple[Tensor, Tensor, Tensor]],
    key: str,
    out: Path,
    before: list[dict],
) -> tuple[dict, dict]:
    w = g.data
    path = directions(w.series[:, 20:, :3].flatten(0, 1)).view(-1, 21)
    now = path[:, 0]
    y = path[:, -1]
    traces = {}
    results = {}
    for arm, (heads, gradient, adaptive) in forecasts.items():
        rows = [
            dict(
                **r,
                fixed=int(heads[i, -1]),
                adaptive=int(adaptive[i]),
                gradient=int(gradient[i]),
                first=int((path[i] == y[i]).long().argmax()),
                predictions=heads[i].tolist(),
                targets=path[i, 5::5].tolist(),
            )
            for i, r in enumerate(before)
        ]
        horizons = []
        for j in range(4):
            truth = path[:, 5 * (j + 1)]
            pred = heads[:, j]
            horizons.append(
                dict(
                    ms=(j + 1) * 250,
                    correct=int((truth == pred).sum()),
                    n=len(y),
                    persistence=int((truth == now).sum()),
                    changes=int((truth != now).sum()),
                    recovered=int(((truth != now) & (truth == pred)).sum()),
                )
            )
        m = dict(
            fixed=stats(y, now, heads[:, -1], path),
            adaptive=stats(y, now, adaptive, path),
            gradient=stats(y, now, gradient, path),
            horizons=horizons,
            updates=len(rows) - len(set(g.flights)),
            intervals=intervals(rows),
        )
        traces[arm] = rows
        results[arm] = record(key, arm, out, m, rows, before)
    return results, traces


def run(root: Path, pool: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    spec = json.loads(SPEC.read_bytes())
    if digest(pool / "results.json") != spec["pool"]:
        raise ValueError("Changed reference")
    previous = json.loads((pool / "results.json").read_bytes())
    if previous["reference"] != spec["reference"] or previous["split"]["overlap"]:
        raise ValueError("Incorrect split or checkpoint")
    encoder, _ = load_inputs(root)
    groups, audit = collect(root, attitude=True)
    save(out, "audit", audit)
    locks = {}
    models = {}
    for arm in ("control", "attitude"):

        def sample(k: str) -> tuple[Signals, Windows]:
            w = groups[k].data
            return inputs(w, encoder, arm == "attitude"), w

        model = fit("rotor", [sample("train"), sample("extra")], sample("dev"), label=arm)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        locks[arm] = dict(hash=fingerprint(model), sha=digest(path))
        models[arm] = model
    save(out, "checkpoints", locks)
    manual, pattern = groups["manual"], groups["pattern"]
    combined = Windows(*(torch.cat(t) for t in zip(manual.data, pattern.data, strict=True)))
    groups["independent"] = Stream(combined, manual.flights + pattern.flights)
    results = {}
    for key in ("euroc", "manual", "pattern", "independent"):
        results[key] = evaluate(
            groups[key], encoder, models, locks, key, out, pool, previous["results"][key]
        )
        save(out, "progress", results)
    for arm in models:
        if (out / f"independent-{arm}.jsonl").read_bytes() != (
            out / f"manual-{arm}.jsonl"
        ).read_bytes() + (out / f"pattern-{arm}.jsonl").read_bytes():
            raise ValueError("Pool changed decisions")
    if fingerprint(encoder) != LATENT:
        raise ValueError("Unpinned latent encoder")
    save(
        out,
        "results",
        dict(
            results=results,
            encoder=LATENT,
            policy=digest(SPEC),
            checkpoints=locks,
            audit=digest(out / "audit.json"),
            passed=all(results[k]["passed"] for k in ("euroc", "independent")),
            retrospective=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "pool", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.pool, args.out)
