"""Compare timing supervision on exactly the previous forecast clocks."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics, data
from .feedback_trial import paired
from .flight_recall import report
from .motion_experts import SOURCES, qualifies
from .recorded_words import digest
from .tii_dynamics import collect
from .trajectory_memory import PLAN, LATENT, check_clock, load_inputs
from .transition_time import NONE, Signals, Timing, examples, labels, observe, replay, train
from .turn_trial import save
from .world_adapter import fingerprint

POLICY = PLAN.with_name("transition-time.json")
ARMS = ("control", "timing")


def splits(root: Path, known: dict[str, str]) -> tuple[list[Bank], list[Bank], list[Bank]]:
    training, dev, test = data(root)
    for label in SOURCES[2:]:
        t, _, b, _ = collect(root, known, label)
        training.append(t)
        test.append(b)
    if [len(b.flights) for b in training + test] != [13613, 18552, 7411, 18195, 448, 3630, 180, 468]:
        raise ValueError("Changed split sizes")
    seen: set[str] = set()
    for bank in training + dev + test:
        if seen.intersection(bank.flights):
            raise ValueError("Recordings shared between splits")
        seen.update(bank.flights)
    return training, dev, test


def score(model: Timing, signals: Signals, b: Bank) -> tuple[dict, list[dict]]:
    online, p = replay(model, signals, b.flights)
    fixed, adaptive = p.logp.argmax(1), online.argmax(1)
    now = signals.now
    y = labels(b.series[:, 20:, :3])
    when, first = p.when.argmax(1), p.first.argmax(1)
    prob = 1 - p.when.softmax(1)[:, NONE]
    event = y.when != NONE
    diagnostics = dict(
        departures=int(event.sum()),
        returns=int((event & (y.end == now)).sum()),
        binCorrect=int((when == y.when).sum()),
        firstCorrect=int(((first == y.first) & event).sum()),
        detected=int(((prob >= 0.5) & event).sum()),
        falseAlarm=int(((prob >= 0.5) & ~event).sum()),
        brier=float((prob - event.float()).square().mean()),
    )
    rows = []
    ticks: dict[str, int] = {}
    for i, key in enumerate(b.flights):
        t = ticks.get(key, 0)
        if t and (
            b.flights[i - 1] != key or not torch.equal(signals.velocity[i], b.series[i - 1, -1, :3])
        ):
            raise ValueError("Feedback does not match the preceding forecast")
        rows.append(
            dict(
                file=key,
                t=t,
                feedback=t - 1 if t else None,
                now=int(now[i]),
                actual=int(y.end[i]),
                fixed=int(fixed[i]),
                adaptive=int(adaptive[i]),
                when=int(y.when[i]),
                predictedBin=int(when[i]),
                first=int(y.first[i]),
                predictedFirst=int(first[i]),
                departureProbability=float(prob[i]),
            )
        )
        ticks[key] = t + 1
    return (
        dict(
            fixed=summary(y.end, now, fixed),
            adaptive=summary(y.end, now, adaptive),
            updates=len(rows) - len(ticks),
            timing=diagnostics,
        ),
        rows,
    )


def passes(scores: dict, name: str, candidate: str = "timing") -> bool:
    return all(
        m["climbs"] > 0
        and qualifies(m)
        and m["correct"] >= max(scores["control"][mode]["correct"], 249 if name == "euroc" else 0)
        for mode in ("fixed", "adaptive")
        for m in [scores[candidate][mode]]
    )


def record(name: str, arm: str, out: Path, m: dict, r: list[dict], reference: list[dict] | None) -> dict:
    if reference is not None:
        for v, original in zip(r, reference, strict=True):
            if any(original[k] != v[k] for k in original):
                raise ValueError("Mismatched prediction clock")
    trace = out / f"{name}-{arm}.jsonl"
    trace.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in r))
    a = m["adaptive"]
    report(dataset=name + " / " + arm, n=len(r), accuracy=a["accuracy"], changed=a["changed"])
    return dict(**m, trace=digest(trace))


def compare(
    name: str,
    b: Bank,
    encoder: Dynamics,
    models: dict[str, Timing],
    locks: dict,
    out: Path,
    reference: list[dict] | None = None,
) -> dict:
    signals = observe(b, encoder, 20)
    hidden = b.series.clone()
    hidden[:, 21:] = torch.nan
    masked = observe(Bank(hidden, torch.empty(0), b.flights), encoder, 20)
    if not all(torch.equal(u, v) for u, v in zip(signals, masked, strict=True)):
        raise ValueError("Future measurements affect model inputs")
    scores = {}
    rows = {}
    for arm in ARMS:
        net = models[arm]
        m, r = score(net, signals, b)
        if (m, r) != score(net, masked, b) or fingerprint(net) != locks[arm]["hash"]:
            raise ValueError("Nonrepeatable replay")
        rows[arm] = r
        scores[arm] = record(name, arm, out, m, r, reference)
    return dict(**scores, paired=paired(rows["control"], rows["timing"]), passed=passes(scores, name))


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    net, known = load_inputs(root)
    training, dev, test = splits(root, known)
    groups = [
        examples(t, net, 20 if key == "px4" else 1) for key, t in zip(SOURCES, training, strict=True)
    ]
    validation = [examples(t, net, 20) for t in dev]
    models = {}
    checkpoints = {}
    for arm in ARMS:
        model = train(groups, validation, arm == "timing")
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        checkpoints[arm] = dict(hash=fingerprint(model), sha=digest(path))
        models[arm] = model
    save(out, "checkpoints", checkpoints)
    results = {}
    for name, b in zip(SOURCES, test, strict=True):
        results[name] = compare(name, b, net, models, checkpoints, out, check_clock(root, name, b))
        save(out, "progress", results)
    save(
        out,
        "results",
        dict(
            policy=digest(POLICY),
            encoder=LATENT,
            results=results,
            train=[len(b.flights) for b in training],
            checkpoints=checkpoints,
            independent=False,
            deployed=False,
            passed=all(r["passed"] for r in results.values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
