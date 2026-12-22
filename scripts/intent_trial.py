"""Use controller references for training supervision, then hide them during flight."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from torch import Tensor

from .context_climb import compare_streams
from .context_trial import Group, examples, progress, cost
from .direction_chain import observe
from .dynamics_trial import Bank, data
from .envelope_trial import aligned
from .flight_context import Context, update
from .flight_intent import Intent, goal_errors, masked_loss, shifted
from .flight_update import segments
from .impulse_trial import locked, forecast_gate, previous_cohorts, bank
from .instrument_motion import EPOCHS, STEPS
from .public_flight import selection, cohort, PLAN
from .public_trial import check_history, climb_breakdown
from .px4_trial import audit
from .recorded_words import digest
from .trajectory_memory import check_clock
from .turn_trial import save
from .impulse_data import fresh, measured
from .inertial_stream import collect
from .world_adapter import fingerprint
from .util_field import motion_keys

SPEC = PLAN.with_name("flight-intent.json")
MODES = ("baseline", "shifted", "aligned")


def labels(root: Path, b: Bank, split: str) -> Tensor:
    folder = root / "external/px4forecast"
    clocks = audit(folder)[split]
    if b.flights != [k for k, ts in clocks.items() for _ in ts]:
        raise ValueError("Mismatched setpoint source")
    target = []
    for a, z in segments(b.flights):
        key = b.flights[a]
        with np.load(folder / "data/flights" / (key + ".npz"), allow_pickle=False) as f:
            target.append(
                goal_errors(
                    f["setpoint_timestamp_us"],
                    f["setpoint_value"],
                    clocks[key],
                    b.series[a:z, 20, :3],
                )
            )
    return torch.cat(target)


def fit(parent: Context, groups: list[Group], label: Tensor, mode: str, out: Path) -> dict:
    if mode not in MODES or len(groups) != 2 or label.shape != (len(groups[1].x), 3):
        raise ValueError("Misaligned reference targets")
    torch.manual_seed(7144)
    gen = torch.Generator().manual_seed(7144)
    model = Intent()
    model.load_state_dict({**model.state_dict(), **parent.state_dict()})
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS * STEPS)
    counts = torch.zeros(len(label), dtype=torch.long)
    for e in range(EPOCHS):
        hits = [0, 0]
        total = 0.0
        n = 0
        for _ in range(STEPS):
            clips = [g.clips[torch.randint(len(g.clips), (5,), generator=gen)] for g in groups]
            x, r, past, y = [
                torch.cat([value[idx] for value, idx in zip(values, clips, strict=True)])
                for values in zip(*[(g.x, g.route, g.past, g.target) for g in groups], strict=True)
            ]
            base, q, k, d = [
                v.unflatten(0, r.shape) for v in model.outputs(x.flatten(0, 1), r.flatten())
            ]
            adapted = update(base, q, k, past, True)
            loss = (cost(base, y) + cost(adapted, y)) / 2
            px = clips[-1]
            counts += torch.bincount(px.flatten(), minlength=len(label))
            if mode != "baseline":
                loss = loss + 0.5 * masked_loss(d[-len(px) :], label[px])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            decay.step()
            total += loss.item()
            for i, m in enumerate((base, adapted)):
                hits[i] += int((m.detach()[:, :, -1].argmax(-1) == y[:, :, -1]).sum())
            n += r.numel()
        progress(
            out,
            stage="Training",
            epoch=e + 1,
            epochs=EPOCHS,
            step=(e + 1) * STEPS,
            loss=total / STEPS,
            n=n,
            correct=hits,
            hash=fingerprint(model),
            arm=mode,
        )
    path = out / "intent.pt"
    torch.save(model.state_dict(), path)
    valid = label.isfinite().all(1)
    return dict(
        hash=fingerprint(model),
        sha=digest(path),
        parameters=sum(p.numel() for p in model.parameters()),
        exposure=sha256(counts.numpy().tobytes()).hexdigest(),
        labels=int((valid & (counts > 0)).sum()),
        presentations=int(counts[valid].sum()),
    )


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    if digest(root / "edge23-01/lock.json") != json.loads(SPEC.read_bytes())["parent"]:
        raise ValueError("Changed starting model")
    parent, encoder = locked(root / "edge23-01")
    training = data(root)[0]
    # Public benchmark loaders also support conditional experiments. Remove the action arrays.
    groups = [
        examples(b._replace(command=torch.empty(0)), encoder, stride)
        for b, stride in zip(training, [20, 1], strict=True)
    ]
    y = labels(root, training[1], "train")
    if int(y.isfinite().all(1).sum()) != 13556:
        raise ValueError("Unexpected training coverage")
    weights: dict = dict(
        policy=digest(SPEC),
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
        windows=[len(g.x) for g in groups],
        arms={},
    )
    for mode in MODES:
        folder = out / mode
        folder.mkdir()
        progress(out, stage="Training", rule=mode)
        target = shifted(y, training[1].flights) if mode == "shifted" else y
        weights["arms"][mode] = fit(parent, groups, target, mode, folder)
    if len({w["exposure"] for w in weights["arms"].values()}) != 1:
        raise ValueError("Unmatched training batches")
    save(out, "lock", weights)
    progress(out, stage="Weights locked")


def inputs(root: Path, out: Path, *, reserved: Bank | None = None) -> dict[str, Bank]:
    return inputs_with_history(root, out, reserved=reserved)[0]


def inputs_with_history(
    root: Path, out: Path, *, reserved: Bank | None = None
) -> tuple[dict[str, Bank], list[Bank]]:
    folder = root / "external"
    roster = folder / "intent27/selection.json"
    if digest(roster) != json.loads(SPEC.read_bytes())["selection"]:
        raise ValueError("Changed test roster")
    reserve = folder / "impulse24/selection.json"
    additional = folder / "vibration26/selection.json"
    args = folder / "px4open23"
    plan = selection(args, reserve=reserve, additional=additional, followup=roster)
    prior, dev, test = previous_cohorts(root)
    # Check clocks against the pinned direction traces before adding any new data.
    check_clock(root, "euroc", test[0])
    check_clock(root, "px4", test[1])
    streams, _ = collect(root)
    prior.extend(bank(s) for s in streams.values())
    old, ledger = fresh(root, prior)
    if ledger != json.loads((root / "impulse24-01/transfer.json").read_bytes()):
        raise ValueError("Earlier aircraft changed")
    prior.append(bank(old))
    earlier = selection(args, reserve=reserve, additional=additional)
    for k, n in (("train", 24), ("transfer", 44)):
        old, ledger = measured(folder / "vibration26", earlier, k, prior, count=n, detailed=True)
        if ledger != json.loads((root / "vibration26-01" / (k + ".json")).read_bytes()):
            raise ValueError("Previous logs changed")
        prior.append(bank(old))
    held, records = cohort(folder / "intent27", plan, "transfer", prior, followup=True)
    if reserved is not None:
        keys = motion_keys(reserved)
        names = set(reserved.flights)
        if any(not names.isdisjoint(b.flights) or keys & motion_keys(b) for b in [*prior, held]):
            raise ValueError("Overlapping reserved flights")
    save(out, "transfer", records)
    banks = dict(euroc=test[0], development=dev[0], px4=test[1], transfer=held)
    for b in banks.values():
        check_history(b)
    return {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}, [*prior, held]


def recovery(y: Tensor, estimates: dict[str, Tensor]) -> dict:
    ok = y.isfinite().all(1)
    if not ok.any():
        raise ValueError("Missing references")
    errors = {}
    for k, x in dict(**estimates, zero=torch.zeros_like(y)).items():
        if x.shape != y.shape or not x.isfinite().all():
            raise ValueError("Invalid estimated reference")
        residual = x[ok] - y[ok]
        errors[k] = dict(
            mae=residual.abs().mean(0).tolist(), rmse=float(residual.square().sum(1).mean().sqrt())
        )
    return dict(n=int(ok.sum()), total=len(y), errors=errors)


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    progress(out, stage="Checking transfer")
    lock = json.loads((out / "lock.json").read_bytes())
    parent, encoder = locked(root / "edge23-01")
    if (
        digest(SPEC) != lock["policy"]
        or digest(root / "edge23-01/lock.json") != json.loads(SPEC.read_bytes())["parent"]
        or set(MODES) != set(lock["arms"])
        or fingerprint(parent) != lock["parent"]
        or fingerprint(encoder) != lock["encoder"]
    ):
        raise ValueError("Invalid training lock")
    heads = {}
    for mode in MODES:
        path = out / mode / "intent.pt"
        if digest(path) != lock["arms"][mode]["sha"]:
            raise ValueError("Incorrect model file")
        model = Intent().eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if fingerprint(model) != lock["arms"][mode]["hash"]:
            raise ValueError("Unexpected checkpoint")
        heads[mode] = model
    banks = inputs(root, out)
    result = compare_streams(out, {k: (encoder, m) for k, m in heads.items()}, banks, realtime)
    vehicles = len({x.split("/")[0] for x in banks["transfer"].flights})
    checks = {}
    climbs: dict = {}
    for split, arms in result["scores"].items():
        reference = None
        climbs[split] = {}
        for mode in MODES:
            rows = aligned(
                out / mode / (split + "-attention.jsonl"), arms[mode]["trace"], reference
            )
            reference = rows
            climbs[split][mode] = climb_breakdown(rows)
        checks[split] = realtime and forecast_gate(
            split,
            arms["aligned"],
            arms["baseline"],
            arms["shifted"],
            climbs[split]["aligned"],
            vehicles,
        )
    if set(checks) != set(banks) or result["n"] != 4278 + len(banks["transfer"].flights):
        raise ValueError("Missing assessment")
    # Evaluate the latent variable on retrospective test logs only after every decision is saved.
    x, expert = observe(banks["px4"], encoder)
    estimates = {k: m.estimate(x, expert) for k, m in heads.items()}
    probe = recovery(labels(root, banks["px4"], "test"), estimates)
    if fingerprint(encoder) != lock["encoder"] or any(
        fingerprint(m) != lock["arms"][k]["hash"] for k, m in heads.items()
    ):
        raise ValueError("Unexpected model update")
    state = dict(stage="Complete", **result)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            climbs=climbs,
            weights=lock,
            transfer=digest(out / "transfer.json"),
            vehicles=vehicles,
            recovery=probe,
            retrospective=["euroc", "development", "px4"],
            deployed=False,
        ),
    )
    save(out, "progress", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["train", "replay"])
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "train":
        train(args.root, args.out)
    else:
        replay(args.root, args.out, args.realtime)
