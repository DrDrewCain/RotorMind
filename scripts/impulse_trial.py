"""Paired inertial ablation on an immutable route-free prediction clock."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F

from .context_climb import compare_streams
from .context_trial import Group, cost, examples, progress
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context, update
from .flight_impulse import Impulse, RULES, change_target, cues
from .impulse_data import SPEC, fresh
from .inertial_stream import Stream, collect
from .instrument_motion import EPOCHS, STEPS
from .motion_experts import qualifies
from .public_flight import cohort, selection
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import check_clock, load_inputs
from .transition_trial import splits
from .turn_trial import save
from .world_adapter import fingerprint

SEED = 7143


class Source(NamedTuple):
    group: Group
    delta: Tensor


def bank(stream: Stream) -> Bank:
    return Bank(stream.data.series, torch.empty(0), stream.flights)


def observed(stream: Stream) -> Tensor:
    sensor = stream.data.sensor
    h = stream.data.series[:, :21]
    return torch.cat([cues(x, y) for x, y in zip(h.split(1024), sensor.split(1024), strict=True)])


def training(stream: Stream, encoder: Dynamics) -> Source:
    g = examples(bank(stream), encoder, 20)
    return Source(
        g._replace(x=torch.cat([g.x, observed(stream)], 1)), change_target(stream.data.series)
    )


def locked(folder: Path) -> tuple[Context, Dynamics]:
    if digest(folder / "lock.json") != json.loads(SPEC.read_bytes())["parent"]:
        raise ValueError("Unknown training parent")
    ref = json.loads((folder / "lock.json").read_bytes())
    model = Context().eval().requires_grad_(False)
    encoder = Dynamics().eval().requires_grad_(False)
    for net, filename, k, h in [
        (model, "attention.pt", "file", "hash"),
        (encoder, "dynamics.pt", "weights", "dynamics"),
    ]:
        path = folder / filename
        if digest(path) != ref[k]:
            raise ValueError("Altered model")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(net) != ref[h]:
            raise ValueError("Wrong weights")
    return model, encoder


def fit(
    parent: Context,
    sources: list[Source],
    rule: str,
    out: Path,
    *,
    architecture: type[Impulse] = Impulse,
    exposure: Tensor | None = None,
) -> Impulse:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = architecture(rule)
    net.load_state_dict({**net.state_dict(), **parent.state_dict()})
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    for e in range(EPOCHS):
        hits = [0, 0]
        n = 0
        total = 0.0
        for _ in range(STEPS):
            batches = []
            runs = []
            for g, target in sources:
                idx = g.clips[torch.randint(len(g.clips), (5,), generator=gen)]
                if exposure is not None and g is sources[-1].group:
                    if exposure.shape != (len(g.x),):
                        raise ValueError("Invalid exposure counter")
                    exposure.add_(torch.bincount(idx.flatten(), minlength=len(exposure)))
                runs.append(g.episodes[idx] if g.episodes is not None else torch.zeros_like(idx))
                batches.append((g.x[idx], g.route[idx], g.past[idx], g.target[idx], target[idx]))
            x, ids, past, y, delta = [torch.cat(list(v)) for v in zip(*batches, strict=True)]
            base, q, k, p = [
                z.unflatten(0, ids.shape) for z in net.predict(x.flatten(0, 1), ids.flatten())
            ]
            episodes = (
                torch.cat(runs) if any(s.group.episodes is not None for s in sources) else None
            )
            adapted = update(base, q, k, past, True, episodes=episodes)
            obj = (cost(base, y) + cost(adapted, y)) / 2
            if net.mode == "impulse":
                obj = obj + 0.5 * F.smooth_l1_loss(p, delta, beta=0.2)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            total += obj.item()
            n += ids.numel()
            for i, logit in enumerate((base, adapted)):
                hits[i] += int((logit.detach()[:, :, -1].argmax(-1) == y[:, :, -1]).sum())
        progress(
            out,
            stage="Training",
            arm=rule,
            epochs=EPOCHS,
            epoch=e + 1,
            step=(e + 1) * STEPS,
            n=n,
            correct=hits,
            loss=total / STEPS,
            hash=fingerprint(net),
        )
    return net.eval().requires_grad_(False)


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Aligning measured flight data")
    parent, encoder = locked(root / "edge23-01")
    streams, receipt = collect(root)
    save(out, "sources", receipt)
    inputs = [training(streams[k], encoder) for k in ("train", "extra")]
    info: dict = dict(
        policy=digest(SPEC),
        sources=digest(out / "sources.json"),
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
        windows=[len(t.delta) for t in inputs],
        clips=[len(t.group.clips) for t in inputs],
        arms={},
    )
    for rule in RULES:
        progress(out, stage="Training", rule=rule)
        folder = out / rule
        folder.mkdir()
        candidate = fit(parent, inputs, rule, folder)
        path = folder / "impulse.pt"
        torch.save(candidate.state_dict(), path)
        info["arms"][rule] = dict(
            hash=fingerprint(candidate),
            sha=digest(path),
            parameters=sum(p.numel() for p in candidate.parameters()),
        )
    save(out, "lock", info)
    progress(out, stage="Weights locked")


def passes(name: str, models: dict, climbs: dict, vehicles: int) -> bool:
    if set(models) != set(RULES) or name not in (
        "euroc",
        "transfer",
        "development",
        "manual",
        "pattern",
    ):
        return False
    return forecast_gate(
        name, models["impulse"], models["motion"], models["measured"], climbs, vehicles
    )


def forecast_gate(
    name: str, candidate: dict, baseline: dict, control: dict, climbs: dict, vehicles: int
) -> bool:
    """Apply the same seven-direction acceptance criteria to matched experiments."""
    for mode in ("fixed", "adaptive"):
        m = candidate[mode]
        onset = climbs[mode]["start"]
        if (
            not qualifies(m)
            or len(m["confusion"]) != 7
            or any(not sum(row) for row in m["confusion"])
            or not m["predictedClimbs"]
            or m["climbsCorrect"] < 0.9 * m["predictedClimbs"]
            or onset["correct"] < 0.9 * onset["n"]
            or m["correct"]
            < max(
                baseline[mode]["correct"],
                control[mode]["correct"],
                candidate["fixed"]["correct"],
                m["steady"]["n"],
                249 if name == "euroc" else 0,
            )
        ):
            return False
        if name == "transfer" and (
            vehicles < 10
            or m["n"] < 500
            or m["changed"]["n"] < 100
            or m["climbs"] < 30
            or onset["n"] < 10
            or not candidate["intervals"][mode][0] >= 0.9
        ):
            return False
    return True


def signals(s: Stream) -> dict:
    """Descriptive sensor audit after scoring. Post-issue changes are never features."""
    v = s.data.series[:, :, :3]
    now = directions(v[:, 20])
    actual = directions(v[:, -1])
    eligible = now != 3
    new = eligible & (actual == 3)
    after = v[:, 25, 1] - v[:, 20, 1]
    velocity = v[:, 20, 1] - v[:, 15, 1]
    accel = s.data.sensor[:, -5:, 4].sum(1) * 0.05
    trials = {}
    for tag, x in [("velocity", velocity), ("imu", accel), ("after", after)]:
        triggered = eligible & (x >= 0.1)
        trials[tag] = dict(
            starts=int((new & triggered).sum()), falseAlarms=int((triggered & ~new).sum())
        )
    return dict(n=len(v), eligible=int(eligible.sum()), starts=int(new.sum()), measurements=trials)


def restore(root: Path, out: Path) -> tuple[dict, dict[str, tuple[Dynamics, Context]]]:
    info = json.loads((out / "lock.json").read_bytes())
    parent, net = locked(root / "edge23-01")
    if (
        info["policy"] != digest(SPEC)
        or info["sources"] != digest(out / "sources.json")
        or fingerprint(parent) != info["parent"]
        or fingerprint(net) != info["encoder"]
    ):
        raise ValueError("Incorrect model provenance")
    models: dict[str, tuple[Dynamics, Context]] = {}
    for rule in RULES:
        state = info["arms"][rule]
        path = out / rule / "impulse.pt"
        if digest(path) != state["sha"]:
            raise ValueError("Changed model")
        model = Impulse(rule).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if fingerprint(model) != state["hash"]:
            raise ValueError("Wrong checkpoint")
        models[rule] = (net, model)
    return info, models


def previous_banks(root: Path) -> list[Bank]:
    return previous_cohorts(root)[0]


def previous_cohorts(root: Path) -> tuple[list[Bank], list[Bank], list[Bank]]:
    """Return the full overlap library plus the original development and test banks."""
    _, known = load_inputs(root)
    training, dev, test = splits(root, known)
    prior = training + dev + test
    folder = root / "external/px4open23"
    plan = selection(folder)
    for split in ("train", "transfer"):
        data, files = cohort(folder, plan, split, prior)
        if files != json.loads((root / "public23-01" / (split + ".json")).read_bytes()):
            raise ValueError("Unverified previous selection")
        prior.append(data)
    return prior, dev, test


def prepare(root: Path, out: Path, info: dict) -> dict[str, Stream]:
    streams, receipt = collect(root)
    if receipt != json.loads((out / "sources.json").read_bytes()) or info["sources"] != digest(
        out / "sources.json"
    ):
        raise ValueError("Changed training or validation sources")
    check_clock(root, "euroc", bank(streams["euroc"]))
    prior = previous_banks(root)
    new, audit = fresh(root, prior + [bank(v) for v in streams.values()])
    save(out, "transfer", audit)
    return dict(
        euroc=streams["euroc"],
        development=streams["dev"],
        manual=streams["manual"],
        pattern=streams["pattern"],
        transfer=new,
    )


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    info, models = restore(root, out)
    progress(out, stage="Checking transfer")
    all_streams = prepare(root, out, info)
    banks = {k: bank(s) for k, s in all_streams.items()}
    for b in banks.values():
        check_history(b)
    extra = {k: observed(s) for k, s in all_streams.items()}
    data = compare_streams(out, models, banks, realtime, extra=extra)
    vehicles = len({k.split("/")[0] for k in banks["transfer"].flights})
    checks = {}
    onset: dict = {}
    diagnostics = {}
    for k, s in all_streams.items():
        diagnostics[k] = signals(s)
        onset[k] = {}
        for rule, (encoder, model) in models.items():
            if (
                fingerprint(model) != info["arms"][rule]["hash"]
                or fingerprint(encoder) != info["encoder"]
            ):
                raise ValueError("Unplanned weight change")
            path = out / rule / (k + "-attention.jsonl")
            if digest(path) != data["scores"][k][rule]["trace"]:
                raise ValueError("Changed trace")
            onset[k][rule] = climb_breakdown(
                [json.loads(r) for r in path.read_bytes().splitlines()]
            )
            if onset[k][rule]["adaptive"]["start"]["n"] != diagnostics[k]["starts"]:
                raise ValueError("Disagreement on climb starts")
        checks[k] = passes(k, data["scores"][k], onset[k]["impulse"], vehicles)
    state = dict(stage="Complete", **data)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            vehicles=vehicles,
            transfer=digest(out / "transfer.json"),
            climbs=onset,
            signals=diagnostics,
            weights=info,
            retrospective=["euroc", "manual", "pattern", "development"],
            deployed=False,
        ),
    )
    save(out, "progress", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train:
        train(args.root, args.out)
    else:
        replay(args.root, args.out, args.realtime)
