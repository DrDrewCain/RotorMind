"""Train matched flight experts and verify route-free, one-second-ahead decisions."""

from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import Tensor

from .aiio_field import SPEC
from .diagnose_recorded import summary
from .dynamics_trial import Dynamics, Bank
from .feedback_trial import paired
from .inertial_stream import Stream, Windows, collect
from .instrument_motion import ARM, Signals, Forecast, encode, fit
from .motion_experts import qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs, check_clock
from .transition_time import correct
from .transition_trial import record
from .turn_trial import save
from .util_trial import intervals
from .world_adapter import fingerprint


def passes(scores: dict, meta: dict, independent: bool, subgroups: list[float]) -> bool:
    if independent and (
        meta["flights"] < 10
        or len(meta["support"]) != 7
        or min(meta["support"]) <= 0
        or len(subgroups) != 4
        or not all(x >= 0.90 for x in subgroups)
    ):
        return False
    for mode in ("fixed", "adaptive"):
        m = scores["rotor"][mode]
        if m["climbs"] <= 0 or not qualifies(m):
            return False
        if m["correct"] < max(
            meta["persistence"],
            scores["motion"][mode]["correct"],
            scores["instruments"][mode]["correct"],
            0 if independent else 249,
        ):
            return False
        if independent and (m["n"] < 1000 or not meta["intervals"][mode][0] >= 0.90):
            return False
    return True


def clock(group: Stream) -> list[dict]:
    current = group.data.series[:, 20, :3]
    target = group.data.series[:, -1, :3]
    now = directions(current).tolist()
    actual = directions(target).tolist()
    counts: dict[str, int] = {}
    records = []
    for i, key in enumerate(group.flights):
        t = counts.get(key, 0)
        if t and (group.flights[i - 1] != key or not torch.equal(current[i], target[i - 1])):
            raise ValueError("Prediction streams must be contiguous")
        counts[key] = t + 1
        records.append(
            dict(file=key, t=t, now=now[i], actual=actual[i], feedback=t - 1 if t else None)
        )
    return records


@torch.no_grad()
def predict(net: Forecast, x: Signals, names: list[str]) -> tuple[Tensor, Tensor]:
    logits = net(x).logits[:, -1].log_softmax(1)
    return logits, correct(logits, x.now, names)


def stats(y: Tensor, now: Tensor, pred: Tensor, path: Tensor) -> dict:
    result = summary(y, now, pred)
    late = (now != y) & (path[:, :11] != y[:, None]).all(1)
    for name, mask in [("newClimb", (y == 3) & (now != 3)), ("late", late)]:
        result[name] = dict(n=int(mask.sum()), correct=int((y[mask] == pred[mask]).sum()))
    return result


def evaluate(
    root: Path,
    out: Path,
    key: str,
    g: Stream,
    net: Dynamics,
    models: dict[str, Forecast],
    locks: dict,
) -> dict:
    w = g.data
    ids = g.flights
    before = clock(g)
    if key == "euroc":
        old = check_clock(root, key, Bank(w.series, torch.empty(0), ids))
        if old != before or len(old) != 448:
            raise ValueError("EuRoC clocks modified")
    x = encode(w, net)
    hidden = w.series.clone()
    hidden[:, 21:] = torch.nan
    stripped = encode(Windows(hidden, w.sensor, torch.full_like(w.rpm, torch.nan)), net)
    if any(not torch.equal(p, q) for p, q in zip(x, stripped, strict=True)):
        raise ValueError("Representation accessed motor or future data")
    endpoints = directions(w.series[:, 20:, :3].flatten(0, 1)).view(-1, 21)
    now, y = endpoints[:, 0], endpoints[:, -1]
    results = {}
    trials = {}
    for arm, model in models.items():
        a, b = predict(model, x, ids)
        aa, bb = predict(model, stripped, ids)
        if not (
            torch.equal(a, aa) and torch.equal(b, bb) and fingerprint(model) == locks[arm]["hash"]
        ):
            raise ValueError("Predictions changed on masked replay")
        cut = max(1, len(ids) // 2)
        prefix = Signals(*(t[:cut] for t in stripped))
        p, q = predict(model, prefix, ids[:cut])
        if not (
            torch.equal(p.argmax(1), a[:cut].argmax(1))
            and torch.equal(q.argmax(1), b[:cut].argmax(1))
        ):
            raise ValueError("Future feedback changed earlier decisions")
        fixed, online = a.argmax(1), b.argmax(1)
        rows = [
            dict(
                **r,
                fixed=int(fixed[i]),
                adaptive=int(online[i]),
                first=int((endpoints[i] == y[i]).long().argmax()),
            )
            for i, r in enumerate(before)
        ]
        m = dict(
            fixed=stats(y, now, fixed, endpoints),
            adaptive=stats(y, now, online, endpoints),
            updates=len(ids) - len(set(ids)),
        )
        results[arm] = record(key, arm, out, m, rows, before)
        trials[arm] = rows
    meta = dict(
        persistence=int((now == y).sum()),
        support=torch.bincount(y, minlength=7).tolist(),
        flights=len({k.partition("/")[0] for k in ids}),
        intervals=intervals(trials["rotor"]),
        sensorDelta=paired(trials["motion"], trials["instruments"]),
        motorDelta=paired(trials["instruments"], trials["rotor"]),
    )
    return dict(**results, **meta)


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    encoder, _ = load_inputs(root)
    groups, audit = collect(root)
    save(out, "audit", audit)

    def sample(name: str) -> tuple[Signals, Windows]:
        w = groups[name].data
        return encode(w, encoder), w

    train = [sample("train"), sample("extra")]
    dev = sample("dev")
    locks = {}
    models = {}
    for arm in ARM:
        model = fit(arm, train, dev)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        locks[arm] = dict(hash=fingerprint(model), sha=digest(path))
        models[arm] = model
    save(out, "checkpoints", locks)
    manual, pattern = groups["manual"], groups["pattern"]
    combined = Windows(*(torch.cat(t) for t in zip(manual.data, pattern.data, strict=True)))
    groups["independent"] = Stream(combined, manual.flights + pattern.flights)
    result = {}
    for key in ("euroc", "manual", "pattern", "independent"):
        result[key] = evaluate(root, out, key, groups[key], encoder, models, locks)
        save(out, "progress", result)
    for arm in ARM:
        if (out / f"independent-{arm}.jsonl").read_bytes() != (
            out / f"manual-{arm}.jsonl"
        ).read_bytes() + (out / f"pattern-{arm}.jsonl").read_bytes():
            raise ValueError("Pool changed decisions")
    sub = [
        result[key]["rotor"][mode]["accuracy"]
        for key in ("manual", "pattern")
        for mode in ("fixed", "adaptive")
    ]
    gates = {
        k: passes(result[k], result[k], k == "independent", sub) for k in ("euroc", "independent")
    }
    save(
        out,
        "results",
        dict(
            results=result,
            gates=gates,
            checkpoints=locks,
            encoder=LATENT,
            policy=digest(SPEC),
            audit=digest(out / "audit.json"),
            passed=all(gates.values()),
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
