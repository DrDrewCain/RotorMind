"""Train inclination, net axial acceleration and normalized thrust readouts on motion alone."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .context_climb import compare_streams
from .public_trial import check_history, climb_breakdown
from .public_flight import cohort, selection
from .intent_trial import inputs_with_history
from .envelope_trial import aligned
from .context_trial import Group, examples, fit, progress
from .dynamics_trial import Bank, data, px
from .flight_load import MODES, Load, effort, objective, targets
from .flight_context import Context
from .impulse_trial import locked, forecast_gate
from .public_flight import PLAN
from .px4_trial import audit
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PLAN.with_name("flight-load.json")
SEED = 7146


def thrust(root: Path, split: str, b: Bank) -> Tensor:
    folder = root / "external/px4forecast"
    groups = audit(folder)[split]
    if [name for name, t in groups.items() for _ in t] != b.flights:
        raise ValueError("Mismatched PX4 order")
    refs = []
    for name, ts in groups.items():
        with np.load(folder / "data/flights" / (name + ".npz"), allow_pickle=False) as f:
            refs.append(effort(f["thrust_timestamp_us"], f["thrust_value"][:, 2], ts))
    return torch.cat(refs)


def train_arm(
    mode: str, folder: Path, groups: list[Group], labels: list[Tensor], parent: Context
) -> dict:
    def initialize() -> Load:
        net = Load()
        net.load_state_dict({**net.state_dict(), **parent.state_dict()})
        return net

    draws = sha256()
    counts = torch.zeros(len(groups[-1].x), dtype=torch.long)

    def supervise(
        net: Context, x: Tensor, route: Tensor, clips: list[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not isinstance(net, Load):
            raise TypeError("Expected a control readout")
        base, q, k, z = net.outputs(x, route)
        for idx in clips:
            draws.update(idx.numpy().tobytes())
        y = torch.cat([v[i] for v, i in zip(labels, clips, strict=True)]).flatten(0, 1)
        return base, q, k, objective(z, y, mode)

    head = fit(
        groups,
        "attention",
        folder,
        initialize=initialize,
        supervise=supervise,
        seed=SEED,
        exposure=counts,
    )
    return dict(
        hash=fingerprint(head),
        sha=digest(folder / "attention.pt"),
        draws=draws.hexdigest(),
        exposure=sha256(counts.numpy().tobytes()).hexdigest(),
        params=sum(p.numel() for p in head.parameters()),
        pxSeen=int((counts > 0).sum()),
        supervisedQuarters=(
            int((counts[:, None] * labels[-1][:, :, 4].isfinite()).sum()) if mode == "load" else 0
        ),
    )


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    if digest(root / "edge23-01/lock.json") != json.loads(SPEC.read_bytes())["parent"]:
        raise ValueError("Changed training weights")
    parent, encoder = locked(root / "edge23-01")
    training = data(root)[0]
    groups = [
        examples(b._replace(command=torch.empty(0)), encoder, stride)
        for b, stride in zip(training, (20, 1), strict=True)
    ]
    ref = thrust(root, "train", training[1])
    if not ref.isfinite().any():
        raise ValueError("No training references")
    labels = [targets(training[0].series), targets(training[1].series, ref)]
    info: dict = dict(
        policy=digest(SPEC),
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
        windows=[len(v) for v in labels],
        requested=int(ref.isfinite().sum()),
        arms={},
    )
    for mode in MODES:
        folder = out / mode
        folder.mkdir()
        progress(out, stage="Training", rule=mode)
        info["arms"][mode] = train_arm(mode, folder, groups, labels, parent)
    if len({(r["draws"], r["exposure"]) for r in info["arms"].values()}) != 1:
        raise ValueError("Unmatched training")
    save(out, "lock", info)
    progress(out, stage="Weights locked")


def load_heads(out: Path, lock: dict) -> dict[str, Load]:
    heads = {}
    for mode in MODES:
        path = out / mode / "attention.pt"
        if digest(path) != lock["arms"][mode]["sha"]:
            raise ValueError("Incorrect model file")
        model = Load().eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if fingerprint(model) != lock["arms"][mode]["hash"]:
            raise ValueError("Unexpected checkpoint")
        heads[mode] = model
    return heads


def replay_banks(root: Path, out: Path) -> tuple[dict[str, Bank], list[Bank]]:
    folder = root / "external/px4forecast"
    own = px(folder, audit(folder)["calibration"])._replace(command=torch.empty(0))
    check_history(own)
    if len(own.flights) != 3817 or len(set(own.flights)) != 28:
        raise ValueError("Unexpected held-out group")
    banks, history = inputs_with_history(root, out, reserved=own)
    banks["calibration"] = own
    cfg = json.loads(SPEC.read_bytes())
    data_root = root / "external"
    loc = data_root / "load29"
    roster = loc / "selection.json"
    prior = root / "contrast28-01"
    if (
        digest(roster) != cfg["selection"]
        or digest(loc / "protocol.json") != cfg["protocol"]
        or digest(prior / "lock.json") != cfg["prior"]
        or digest(out / "transfer.json") != digest(prior / "transfer.json")
    ):
        raise ValueError("Changed roster or comparison")
    plan = selection(
        data_root / "px4open23",
        reserve=data_root / "impulse24/selection.json",
        additional=data_root / "vibration26/selection.json",
        followup=data_root / "intent27/selection.json",
        next_sample=roster,
    )
    fresh, receipt = cohort(loc, plan, "transfer", [*history, own], next_sample=True)
    check_history(fresh)
    save(out, "fresh", receipt)
    banks["fresh"] = fresh._replace(command=torch.empty(0))
    return banks, [*history, own, fresh]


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
    heads = load_heads(out, lock)
    banks, history = replay_banks(root, out)
    del history
    prior = root / "contrast28-01"
    result = compare_streams(out, {k: (encoder, m) for k, m in heads.items()}, banks, realtime)
    checks = {}
    climbs: dict = {}
    counts = {k: len({n.split("/")[0] for n in b.flights}) for k, b in banks.items()}
    previous = json.loads((prior / "results.json").read_bytes())["progress"]["scores"]
    for split, arms in result["scores"].items():
        reference = None
        if split != "fresh":
            reference = aligned(
                prior / "baseline" / (split + "-attention.jsonl"),
                previous[split]["baseline"]["trace"],
            )
        climbs[split] = {}
        for mode in MODES:
            rows = aligned(
                out / mode / (split + "-attention.jsonl"), arms[mode]["trace"], reference
            )
            reference = rows
            climbs[split][mode] = climb_breakdown(rows)
        checks[split] = realtime and forecast_gate(
            "transfer" if split in ("calibration", "fresh") else split,
            arms["load"],
            arms["baseline"],
            arms["tilt"],
            climbs[split]["load"],
            counts[split],
        )
    if set(checks) != set(banks) or result["n"] != 12148 + len(banks["fresh"].flights):
        raise ValueError("Missing assessment")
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
            vehicles=counts["fresh"],
            fresh=digest(out / "fresh.json"),
            calibrationVehicles=counts["calibration"],
            retrospective=["euroc", "development", "px4", "transfer", "calibration"],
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
