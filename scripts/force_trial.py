"""Train and replay a velocity correction under matched route-free conditions."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import Tensor

from .context_climb import compare_streams
from .context_trial import Group, examples, fit, progress
from .direction_chain import observe
from .dynamics_trial import Bank, Dynamics, data
from .envelope_trial import aligned
from .flight_context import Context
from .force_flight import MODES, Force, history, integrate, labels, objective
from .impulse_trial import locked, forecast_gate
from .load_trial import SPEC as PREVIOUS, load_heads, replay_banks, thrust
from .public_flight import selection, cohort
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PREVIOUS.with_name("flight-force.json")
SEED = 7147


def initialize(root: Path) -> tuple[Force, Dynamics]:
    previous = root / "load29-01"
    if digest(previous / "lock.json") != json.loads(SPEC.read_bytes())["parent"]:
        raise ValueError("Unexpected training source")
    meta = json.loads((previous / "lock.json").read_bytes())
    _, encoder = locked(root / "edge23-01")
    if fingerprint(encoder) != meta["encoder"] or digest(PREVIOUS) != meta["policy"]:
        raise ValueError("Unexpected training encoder or policy")
    origin = load_heads(previous, meta)["load"]
    torch.manual_seed(SEED)
    parent = Force("learned")
    parent.load_state_dict({**parent.state_dict(), **origin.state_dict()})
    return parent.requires_grad_(False).eval(), encoder


def train_arm(
    mode: str,
    parent: Force,
    folder: Path,
    groups: list[Group],
    refs: list[Tensor],
    *,
    factory: Callable[[], Force] | None = None,
    joint: Dynamics | None = None,
    series: list[Tensor] | None = None,
) -> dict:
    draws = sha256()
    counts = torch.zeros(len(groups[-1].x), dtype=torch.long)

    def supervise(
        net: Context, x: Tensor, route: Tensor, clips: list[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not isinstance(net, Force) or net.mode != mode:
            raise ValueError("Unexpected transverse model")
        for idx in clips:
            draws.update(idx.numpy().tobytes())
        y = torch.cat([v[i] for v, i in zip(refs, clips, strict=True)]).flatten(0, 1)
        base, q, k, z = net.estimate(x, route)
        return base, q, k, objective(z, y, x[:, 174:185])

    head = fit(
        groups,
        "attention",
        folder,
        parent=parent,
        initialize=factory or (lambda: Force(mode)),
        seed=SEED,
        supervise=supervise,
        exposure=counts,
        joint=joint,
        series=series,
    )
    info = json.loads((folder / "progress.json").read_bytes())
    if info["initial_lr"] != 0.001 or info["step"] != 1040:
        raise ValueError("Wrong optimizer schedule")
    return dict(
        hash=fingerprint(head),
        sha=digest(folder / "attention.pt"),
        draws=draws.hexdigest(),
        exposure=sha256(counts.numpy().tobytes()).hexdigest(),
        pxSeen=int((counts > 0).sum()),
        params=sum(p.numel() for p in head.parameters()),
        initial_lr=info["initial_lr"],
    )


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    parent, encoder = initialize(root)
    banks = data(root)[0]
    groups = []
    for b, stride in zip(banks, (20, 1), strict=True):
        g = examples(b._replace(command=torch.empty(0)), encoder, stride)
        groups.append(g._replace(x=torch.cat([g.x, history(b.series[:, :21])], 1)))
    refs = [labels(banks[0].series, None), labels(banks[1].series, thrust(root, "train", banks[1]))]
    arms = {}
    for mode in MODES:
        folder = out / mode
        folder.mkdir()
        progress(out, stage="Training", rule=mode)
        arms[mode] = train_arm(mode, parent, folder, groups, refs)
    if len({(r["draws"], r["exposure"]) for r in arms.values()}) != 1:
        raise ValueError("Unmatched training")
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            parent=fingerprint(parent),
            encoder=fingerprint(encoder),
            arms=arms,
            windows=[len(r) for r in refs],
            supervised=[int(r[:, :, 8].isfinite().sum()) for r in refs],
        ),
    )
    progress(out, stage="Weights locked")


def models(out: Path, lock: dict) -> dict[str, Force]:
    heads = {}
    for mode in MODES:
        p = out / mode / "attention.pt"
        if digest(p) != lock["arms"][mode]["sha"]:
            raise ValueError("Unknown weights")
        net = Force(mode).requires_grad_(False).eval()
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        if fingerprint(net) != lock["arms"][mode]["hash"]:
            raise ValueError("Mismatched checkpoint")
        heads[mode] = net
    return heads


def assessment_banks(root: Path, out: Path) -> tuple[dict[str, Bank], list[Bank]]:
    cfg = json.loads(SPEC.read_bytes())
    ext = root / "external"
    loc = ext / "force30"
    sheet = loc / "selection.json"
    if digest(sheet) != cfg["selection"] or digest(loc / "protocol.json") != cfg["protocol"]:
        raise ValueError("Changed independent cohort")
    banks, prior = replay_banks(root, out)
    prev = json.loads((root / "load29-01/results.json").read_bytes())
    if any(digest(out / (k + ".json")) != prev[k] for k in ("fresh", "transfer")):
        raise ValueError("Changed prior receipts")
    plan = selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=(sheet,),
    )
    new, receipt = cohort(loc, plan, "transfer", prior, next_sample=True)
    check_history(new)
    save(out, "independent", receipt)
    banks["independent"] = new._replace(command=torch.empty(0))
    return banks, [*prior, new]


def assessment(root: Path, out: Path) -> dict[str, Bank]:
    return assessment_banks(root, out)[0]


def errors(b: Bank, encoder: Dynamics, model: Force, rows: list[dict]) -> dict:
    obs = history(b.series[:, :21])
    x, route = observe(b, encoder)
    logits, _, _, z = model.estimate(torch.cat([x, obs], 1), route)
    if [x["file"] for x in rows] != b.flights or [x["fixed"] for x in rows] != logits[:, -1].argmax(
        1
    ).tolist():
        raise ValueError("Unexpected offline prediction")
    y = labels(b.series, None)
    v = integrate(obs, z, model.mode)
    target = y[:, :, 8:]
    delta = y[:, :, 5:8]
    report = []
    for i in range(4):
        mask = target[:, i].isfinite().all(1)
        side = delta[:, i].isfinite().all(1)
        if not mask.any() or not side.any():
            raise ValueError("No complete observations")
        report.append(
            dict(
                n=int(mask.sum()),
                velocity=float((v[mask, i] - target[mask, i]).norm(dim=1).mean()),
                constant=float((obs[mask, :3] - target[mask, i]).norm(dim=1).mean()),
                count=int(side.sum()),
                change=float(
                    (z[side, i, 5:].clamp(-5, 5).sinh() - delta[side, i]).norm(dim=1).mean()
                ),
                repeat=float(delta[side, i].norm(dim=1).mean()),
            )
        )
    return dict(intervals=report)


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    progress(out, stage="Checking transfer")
    lock = json.loads((out / "lock.json").read_bytes())
    parent, encoder = initialize(root)
    if (
        digest(SPEC) != lock["policy"]
        or fingerprint(parent) != lock["parent"]
        or fingerprint(encoder) != lock["encoder"]
    ):
        raise ValueError("Changed training contract")
    heads = models(out, lock)
    banks = assessment(root, out)
    extra = {k: history(b.series[:, :21]) for k, b in banks.items()}
    result = compare_streams(
        out, {k: (encoder, m) for k, m in heads.items()}, banks, realtime, extra=extra
    )
    prior = root / "load29-01"
    previous = json.loads((prior / "results.json").read_bytes())["progress"]["scores"]
    if set(banks) != set(previous) | {"independent"} or result["n"] != 14406 + len(
        banks["independent"].flights
    ):
        raise ValueError("Incomplete clocks")
    checks = {}
    climbs: dict = {}
    recovery: dict = {}
    counts = {k: len({name.split("/")[0] for name in b.flights}) for k, b in banks.items()}
    for key, arms in result["scores"].items():
        reference = None
        if key in previous:
            reference = aligned(
                prior / "load" / (key + "-attention.jsonl"), previous[key]["load"]["trace"]
            )
        climbs[key] = {}
        recovery[key] = {}
        for mode in MODES:
            rows = aligned(out / mode / (key + "-attention.jsonl"), arms[mode]["trace"], reference)
            reference = rows
            climbs[key][mode] = climb_breakdown(rows)
            recovery[key][mode] = errors(banks[key], encoder, heads[mode], rows)
        checks[key] = (
            realtime
            and forecast_gate(
                "transfer" if key in ("independent", "fresh", "calibration") else key,
                arms["learned"],
                arms["axial"],
                arms["carry"],
                climbs[key]["learned"],
                counts[key],
            )
            and (
                key not in previous
                or all(
                    arms["learned"][m]["correct"] >= previous[key]["load"][m]["correct"]
                    for m in ("fixed", "adaptive")
                )
            )
        )
    if (
        set(checks) != set(banks)
        or fingerprint(encoder) != lock["encoder"]
        or any(fingerprint(v) != lock["arms"][k]["hash"] for k, v in heads.items())
    ):
        raise ValueError("Unverified replay")
    state = dict(stage="Complete", **result)
    save(
        out,
        "results",
        dict(
            progress=state,
            checks=checks,
            climbs=climbs,
            recovery=recovery,
            weights=lock,
            vehicles=counts,
            receipts={k: digest(out / (k + ".json")) for k in ("fresh", "transfer", "independent")},
            retrospective=list(previous),
            deployed=False,
        ),
    )
    save(out, "progress", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("train", "replay"))
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "train":
        train(args.root, args.out)
    else:
        replay(args.root, args.out, args.realtime)
