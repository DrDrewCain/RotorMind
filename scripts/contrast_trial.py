"""Matched trajectory contrast, with the original route-free forecast and delayed replay."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import Tensor

from .context_climb import compare_streams
from .context_trial import Group, examples, fit, progress
from .direction_chain import observe
from .dynamics_trial import Bank, data, px
from .envelope_trial import aligned
from .flight_contrast import match_pairs, pair_loss, preference
from .flight_context import Context
from .impulse_trial import forecast_gate, locked
from .intent_trial import inputs
from .public_flight import PLAN
from .public_trial import check_history, climb_breakdown
from .px4_trial import audit
from .recorded_words import digest
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PLAN.with_name("flight-contrast.json")
MODES = ("baseline", "point", "matched")
SEED = 7145


def targets(b: Bank, x: Tensor, route: Tensor, stride: int) -> Tensor:
    return match_pairs(
        x,
        directions(b.series[:, 20, :3]),
        directions(b.series[:, -1, :3]),
        route,
        b.flights,
        stride,
    )


def train_arm(
    mode: str, folder: Path, groups: list[Group], pairs: list[Tensor], parent: Context
) -> dict:
    gen = torch.Generator().manual_seed(SEED + 1)
    draws = sha256()
    count = torch.zeros(len(groups[-1].x), dtype=torch.long)

    def auxiliary(model: Context) -> Tensor:
        sampled = []
        for g, p in zip(groups, pairs, strict=True):
            idx = p[torch.randint(len(p), (32,), generator=gen)]
            draws.update(idx.numpy().tobytes())
            sampled.append((g.x[idx], g.route[idx], g.target[idx, -1]))
        x, route, y = [torch.cat(t) for t in zip(*sampled, strict=True)]
        logits = model(x.flatten(0, 1), route.flatten())[0][:, -1].view(-1, 2, 7)
        return 0.5 * pair_loss(logits, y, mode)

    net = fit(
        groups, "attention", folder, parent=parent, seed=SEED, regularizer=auxiliary, exposure=count
    )
    return dict(
        hash=fingerprint(net),
        sha=digest(folder / "attention.pt"),
        pairs=draws.hexdigest(),
        exposure=sha256(count.numpy().tobytes()).hexdigest(),
        params=sum(p.numel() for p in net.parameters()),
    )


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    if digest(root / "edge23-01/lock.json") != json.loads(SPEC.read_bytes())["parent"]:
        raise ValueError("Unexpected starting point")
    parent, encoder = locked(root / "edge23-01")
    training = data(root)[0]
    groups = []
    pairs = []
    for b, stride in zip(training, (20, 1), strict=True):
        g = examples(b._replace(command=torch.empty(0)), encoder, stride)
        groups.append(g)
        pairs.append(targets(b, g.x, g.route, stride))
    if any(not len(p) for p in pairs):
        raise ValueError("Missing training pairs")
    info: dict = dict(
        policy=digest(SPEC),
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
        pairCounts=[len(p) for p in pairs],
        arms={},
    )
    for mode in MODES:
        folder = out / mode
        folder.mkdir()
        progress(out, stage="Training", rule=mode, pairCounts=info["pairCounts"])
        info["arms"][mode] = train_arm(mode, folder, groups, pairs, parent)
    if len({(w["pairs"], w["exposure"]) for w in info["arms"].values()}) != 1:
        raise ValueError("Mismatched sampling")
    save(out, "lock", info)
    progress(out, stage="Weights locked")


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
        path = out / mode / "attention.pt"
        if digest(path) != lock["arms"][mode]["sha"]:
            raise ValueError("Incorrect model file")
        model = Context().eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if fingerprint(model) != lock["arms"][mode]["hash"]:
            raise ValueError("Unexpected checkpoint")
        heads[mode] = model
    folder = root / "external/px4forecast"
    own = px(folder, audit(folder)["calibration"])._replace(command=torch.empty(0))
    check_history(own)
    if len(own.flights) != 3817 or len(set(own.flights)) != 28:
        raise ValueError("Unexpected held-out group")
    banks = inputs(root, out, reserved=own)
    banks["calibration"] = own
    if digest(out / "transfer.json") != json.loads(SPEC.read_bytes())["replay"]:
        raise ValueError("Changed transfer aircraft")
    result = compare_streams(out, {k: (encoder, m) for k, m in heads.items()}, banks, realtime)
    checks = {}
    climbs: dict = {}
    counts = {k: len({n.split("/")[0] for n in b.flights}) for k, b in banks.items()}
    prior = root / "intent27-01"
    previous = json.loads((prior / "results.json").read_bytes())["progress"]["scores"]
    for split, arms in result["scores"].items():
        reference = None
        if split != "calibration":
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
            "transfer" if split == "calibration" else split,
            arms["matched"],
            arms["baseline"],
            arms["point"],
            climbs[split]["matched"],
            counts[split],
        )
    if set(checks) != set(banks) or result["n"] != 12148:
        raise ValueError("Missing assessment")
    # Retrospective pairing needs the future label, so run it only after saving every forecast.
    ranking: dict = {}
    for split, b in banks.items():
        x, route = observe(b, encoder)
        idx = targets(b, x, route, 1)
        y = directions(b.series[:, -1, :3])
        ranking[split] = {"n": len(idx)}
        for mode, model in heads.items():
            pred = model(x, route)[0][:, -1]
            ranking[split][mode] = int((preference(pred[idx], y[idx]) > 0).sum()) if len(idx) else 0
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
            vehicles=counts["transfer"],
            calibrationVehicles=counts["calibration"],
            ranking=ranking,
            retrospective=["euroc", "development", "px4", "transfer"],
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
