"""Replay independent streams at one decision per second with a one-tick scoring delay."""

from __future__ import annotations
import argparse
from collections.abc import Iterator
import json
from pathlib import Path
import time
import torch

from .context_data import recordings
from .context_trial import ARMS, SPEC, progress
from .direction_chain import observe
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context, update
from .flight_update import STEPS_PER_CLIP, past_outcomes, segments
from .motion_experts import SOURCES, qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import check_clock, load_inputs, LATENT
from .transition_trial import splits, record
from .turn_trial import save
from .util_trial import subset, intervals
from .world_adapter import fingerprint


def locked(out: Path) -> dict[str, Context]:
    lock = json.loads((out / "lock.json").read_bytes())
    if lock["policy"] != digest(SPEC) or lock["encoder"] != LATENT:
        raise ValueError("Mismatched protocol")
    models = {}
    for name in ARMS:
        pin = lock["models"][name]
        path = out / (name + ".pt")
        if digest(path) != pin["file"]:
            raise ValueError("Wrong weights")
        net = Context().eval().requires_grad_(False)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net) != pin["hash"]:
            raise ValueError("Mismatched fingerprint")
        models[name] = net
    return models


def prepare(root: Path, out: Path) -> tuple[Dynamics, dict[str, Context], dict[str, Bank]]:
    models = locked(out)
    progress(out, stage="Checking transfer data")
    encoder, known = load_inputs(root)
    train, dev, test = splits(root, known)
    banks = dict(zip(SOURCES, test, strict=True))
    for name, b in banks.items():
        check_clock(root, name, b)
    tracks, audit = recordings(root, train + dev + test, SPEC)
    banks.update(tracks)
    for b in banks.values():
        for a, z in segments(b.flights):
            if not torch.equal(b.series[a : z - 1, 20:, :3], b.series[a + 1 : z, :21, :3]):
                raise ValueError("Incorrect feedback interval")
    save(out, "audit", audit)
    return encoder, models, banks


def issue(
    b: Bank, encoder: Dynamics, models: dict[str, Context], *, extra: torch.Tensor | None = None
) -> Iterator[list[dict]]:
    """Give each aircraft a bounded prefix. The predictor receives no target tensors."""
    if b.series.shape != (len(b.flights), 21, 6):
        raise ValueError("Pass observed history only")
    if extra is not None and (
        len(extra) != len(b.flights) or extra.ndim != 2 or not torch.isfinite(extra).all()
    ):
        raise ValueError("Misaligned prefix features")
    flights = list(segments(b.flights))
    for t in range(max(z - a for a, z in flights)):
        idx = [a + t for a, z in flights if a + t < z]
        count = min(t + 1, STEPS_PER_CLIP)
        i = torch.tensor(idx)[:, None] + torch.arange(1 - count, 1)
        h = b.series[i].flatten(0, 1)
        x, route = observe(Bank(h, torch.empty(0), [""] * len(h)), encoder)
        if extra is not None:
            x = torch.cat([x, extra[i].flatten(0, 1)], 1)
        seen = past_outcomes(h).unflatten(0, i.shape)
        rows = [
            dict(index=j, file=b.flights[j], t=t, now=int(now), feedback=t - 1 if t else None)
            for j, now in zip(idx, seen[:, -1, -1], strict=True)
        ]
        for arm, net in models.items():
            base, q, k = [v.unflatten(0, i.shape) for v in net(x, route)]
            adjusted = update(base, q, k, seen, arm == "attention")
            prediction = torch.stack([v[:, -1, -1].argmax(1) for v in (base, adjusted)], 1)
            for row, p in zip(rows, prediction.tolist(), strict=True):
                row[arm] = p
        yield rows


def evaluate(arms: dict, counts: list[int], original: bool = False) -> bool:
    if set(arms) != set(ARMS) or len(counts) != 7 or min(counts) <= 0:
        return False
    for mode in ("fixed", "adaptive"):
        a = arms["attention"][mode]
        if not qualifies(a) or a["correct"] < max(
            a["steady"]["n"],
            arms["average"][mode]["correct"],
            arms["attention"]["fixed"]["correct"],
            249 if original else 0,
        ):
            return False
    return True


def verify(
    name: str,
    b: Bank,
    rows: list[dict],
    models: dict[str, Context],
    encoder: Dynamics,
    out: Path,
    *,
    extra: torch.Tensor | None = None,
) -> dict:
    # Check single-recording inference with independent, batch-computed features.
    x, route = observe(b, encoder)
    if extra is not None:
        x = torch.cat([x, extra], 1)
    past = past_outcomes(b.series)
    # prepare() checks the four benchmark clocks against the pinned original traces.
    labels = directions(b.series[:, -1, :3]).tolist()
    reference = [
        dict(
            file=b.flights[i],
            t=i - a,
            now=int(past[i, -1]),
            actual=labels[i],
            feedback=i - a - 1 if i > a else None,
        )
        for a, z in segments(b.flights)
        for i in range(a, z)
    ]
    arms = {}
    rows.sort(key=lambda r: r["index"])
    for arm, model in models.items():
        base, q, k = model(x, route)
        online = []
        for a, z in segments(b.flights):
            for j in range(a, z):
                s = slice(max(a, j - STEPS_PER_CLIP + 1), j + 1)
                result = update(
                    base[None, s], q[None, s], k[None, s], past[None, s], arm == "attention"
                )
                online.append(int(result[0, -1, -1].argmax()))
        trace = []
        for i, (r, f, u) in enumerate(
            zip(rows, base[:, -1].argmax(1).tolist(), online, strict=True)
        ):
            if (
                r["index"] != i
                or r["file"] != b.flights[i]
                or [f, u] != r[arm]
                or (
                    r["t"]
                    and (r["now"] != rows[i - 1]["actual"] or r["file"] != rows[i - 1]["file"])
                )
            ):
                raise ValueError("Inconsistent online forecasts")
            trace.append(
                dict(
                    file=r["file"],
                    t=r["t"],
                    now=r["now"],
                    actual=r["actual"],
                    feedback=r["feedback"],
                    fixed=f,
                    adaptive=u,
                )
            )
        m = subset(trace)
        if len({r["file"].split("/")[0] for r in trace}) > 1:
            m["intervals"] = intervals(trace)
        arms[arm] = record(name, arm, out, m, trace, reference)
    support = torch.bincount(torch.tensor([r["actual"] for r in rows]), minlength=7).tolist()
    return dict(arms=arms, support=support, passed=evaluate(arms, support, name == "euroc"))


def account(c: dict, r: dict, y: int) -> None:
    p = r["attention"][1]
    c["n"] += 1
    c["repeat"] += int(y == r["now"])
    c["average"] += int(y == r["average"][1])
    c["fixed"] += int(y == r["attention"][0])
    c["adaptive"] += int(y == p)
    c["changed"] += int(y != r["now"])
    c["changes"] += int(y != r["now"] and y == p)
    c["up"] += int(y == 3)
    c["climbs"] += int(y == 3 and p == 3)
    c["updates"] += int(r["feedback"] is not None)


@torch.inference_mode()
def run(
    out: Path, encoder: Dynamics, models: dict[str, Context], banks: dict[str, Bank], realtime: bool
) -> None:
    streams = {
        k: issue(Bank(b.series[:, :21], torch.empty(0), b.flights), encoder, models)
        for k, b in banks.items()
    }
    scores = {
        k: dict(
            total=len(b.flights),
            n=0,
            repeat=0,
            average=0,
            fixed=0,
            adaptive=0,
            changed=0,
            changes=0,
            up=0,
            climbs=0,
            updates=0,
        )
        for k, b in banks.items()
    }
    rows: dict[str, list[dict]] = {k: [] for k in banks}
    pending: dict[str, list[dict]] = {}
    total = sum(c["total"] for c in scores.values())
    start = time.monotonic()
    tick = 0
    while streams or pending:
        if realtime:
            time.sleep(max(0.0, start + tick - time.monotonic()))
        for key, items in pending.items():
            # Delayed scoring is isolated from prediction memory.
            for r in items:
                y = int(directions(banks[key].series[r["index"], -1:, :3])[0])
                account(scores[key], r, y)
                rows[key].append(dict(**r, actual=y))
        pending = {}
        for key, g in list(streams.items()):
            items = next(g, [])
            if not items:
                del streams[key]
            else:
                pending[key] = items
        n = sum(c["n"] for c in scores.values())
        updates = sum(c["updates"] for c in scores.values())
        data = dict(
            n=n,
            total=total,
            updates=updates,
            cohorts=scores,
            tick=tick,
            seconds=time.monotonic() - start,
            realtime=realtime,
        )
        save(
            out,
            "progress",
            dict(at=time.time(), stage="Playing" if n < total else "Verifying", **data),
        )
        tick += 1
    if n != total or updates != total - sum(len(set(b.flights)) for b in banks.values()):
        raise ValueError("Missing or repeated feedback")
    results = {}
    for key, b in banks.items():
        s = verify(key, b, rows[key], models, encoder, out)
        a = s["arms"]["attention"]
        if any(a[m]["correct"] != scores[key][m] for m in ("fixed", "adaptive")):
            raise ValueError("Live and offline totals differ")
        results[key] = s
    new = json.loads((out / "audit.json").read_bytes())["new"]
    coverage = dict(
        flights=len(new),
        **{k: sum(scores[name][k] for name in new) for k in ("n", "changed", "up")},
    )
    enough = (
        coverage["flights"] >= 10
        and coverage["n"] >= 500
        and coverage["changed"] >= 100
        and coverage["up"] >= 30
    )
    passed = enough and all(item["passed"] for item in results.values())
    lock = json.loads((out / "lock.json").read_bytes())
    if any(fingerprint(m) != lock["models"][k]["hash"] for k, m in models.items()):
        raise ValueError("Weights changed during replay")
    progress(out, stage="Field criteria met" if passed else "Below target", **data)
    save(
        out,
        "results",
        dict(passed=passed, coverage=coverage, results=results, weights=lock, progress=data),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.out, *prepare(args.root, args.out), args.realtime)
