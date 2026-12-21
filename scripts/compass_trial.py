"""Matched test of horizontal frame consistency in recorded flight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .compass_flight import Compass, compass_inputs, turn_ids
from .context_climb import compare_streams
from .context_trial import examples, progress
from .dynamics_trial import Bank, data, px
from .envelope_trial import aligned
from .force_encoder import verify_pair
from .force_flight import labels
from .force_trial import SPEC as PREVIOUS, assessment_banks, initialize, models, train_arm
from .impulse_trial import forecast_gate
from .load_trial import thrust
from .public_flight import cohort, selection
from .public_trial import check_history, climb_breakdown
from .px4_trial import audit
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PREVIOUS.with_name("flight-compass.json")


def reference(root: Path) -> dict:
    policy = json.loads(SPEC.read_bytes())
    path = root / "force30-01/lock.json"
    if digest(path) != policy["reference"]:
        raise ValueError("Unexpected force checkpoint")
    ref = json.loads(path.read_bytes())
    if not isinstance(ref, dict) or ref.get("policy") != digest(PREVIOUS):
        raise ValueError("Changed reference policy")
    return ref


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    ref = reference(root)
    parent, encoder = initialize(root)
    if fingerprint(parent) != ref["parent"] or fingerprint(encoder) != ref["encoder"]:
        raise ValueError("Unexpected starting weights")
    banks = data(root)[0]
    groups = []
    for b, stride in zip(banks, (20, 1), strict=True):
        g = examples(b._replace(command=torch.empty(0)), encoder, stride)
        views, route = compass_inputs(b.series[:, :21], encoder)
        if not torch.equal(route, g.route) or not torch.equal(views[:, :174], g.x):
            raise ValueError("Unmatched original frame")
        groups.append(g._replace(x=views))
    targets = [
        labels(banks[0].series, None),
        labels(banks[1].series, thrust(root, "train", banks[1])),
    ]
    if [len(y) for y in targets] != ref["windows"]:
        raise ValueError("Unmatched training windows")
    folder = out / "trained"
    folder.mkdir()
    progress(out, stage="Training")
    info = train_arm("learned", parent, folder, groups, targets, factory=lambda: Compass(True))
    verify_pair(info, ref["arms"]["learned"])
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            encoder=fingerprint(encoder),
            parent=fingerprint(parent),
            reference=ref["arms"]["learned"],
            trained=info,
            windows=ref["windows"],
        ),
    )
    progress(out, stage="Weights locked")


def assessment(root: Path, out: Path) -> dict[str, Bank]:
    cfg = json.loads(SPEC.read_bytes())
    ext = root / "external"
    loc = ext / "compass32"
    sheet = loc / "selection.json"
    if digest(sheet) != cfg["selection"] or digest(loc / "protocol.json") != cfg["protocol"]:
        raise ValueError("Changed independent cohort")
    banks, prior = assessment_banks(root, out)
    prev = json.loads((root / "force30-01/results.json").read_bytes())
    if any(
        digest(out / (k + ".json")) != prev["receipts"][k]
        for k in ("fresh", "transfer", "independent")
    ):
        raise ValueError("Changed prior receipts")
    plan = selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=(ext / "force30/selection.json", sheet),
    )
    new, receipt = cohort(loc, plan, "transfer", prior, next_sample=True)
    check_history(new)
    save(out, "unseen", receipt)
    folder = ext / "px4forecast"
    dev = px(folder, audit(folder)["validation"])
    check_history(dev)
    return dict(
        euroc=banks["euroc"],
        development=banks["development"],
        px4=banks["px4"],
        px4dev=dev._replace(command=torch.empty(0)),
        unseen=new._replace(command=torch.empty(0)),
    )


def heads(root: Path, out: Path, lock: dict) -> dict[str, Compass]:
    ref = reference(root)
    verify_pair(lock["trained"], ref["arms"]["learned"])
    old = models(root / "force30-01", ref)["learned"]
    path = out / "trained/attention.pt"
    if digest(path) != lock["trained"]["sha"] or ref["arms"]["learned"] != lock["reference"]:
        raise ValueError("Unmatched weights")
    arms = {}
    for arm in ("native", "pooled", "trained"):
        head = Compass(arm != "native").requires_grad_(False).eval()
        if arm == "trained":
            head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        else:
            head.load_state_dict(old.state_dict())
            (out / arm).mkdir(exist_ok=True)
        if fingerprint(head) != lock["trained" if arm == "trained" else "reference"]["hash"]:
            raise ValueError("Mismatched checkpoint")
        arms[arm] = head
    return arms


def consistency(model: Compass, x: Tensor, expert: Tensor, rows: list[dict]) -> dict:
    """Cycle the initial heading. Count each measured decision at most once."""
    values = []
    for i in range(4):
        logits, _, _ = model(x.roll(-185 * i, 1), expert)
        values.append(logits[:, -1].index_select(1, turn_ids(i).to(x.device)))
    scores = torch.stack(values)
    pred = scores.argmax(-1)
    if pred[0].tolist() != [row["fixed"] for row in rows] or not scores.isfinite().all():
        raise ValueError("Inconsistent original prediction")
    return dict(
        n=len(rows),
        disagree=int((pred != pred[:1]).any(0).sum()),
        maxDifference=float((scores - scores[:1]).abs().max()),
    )


def original(root: Path, key: str) -> list[dict] | None:
    if key == "unseen":
        return None
    if key == "px4dev":
        folder = root / "encoder31-01/px4dev"
        score = json.loads((folder / "results.json").read_bytes())["state"]["scores"][key]["fixed"]
        return aligned(folder / "fixed/px4dev-attention.jsonl", score["trace"])
    folder = root / "force30-01"
    score = json.loads((folder / "results.json").read_bytes())["progress"]["scores"][key]["learned"]
    return aligned(folder / "learned" / (key + "-attention.jsonl"), score["trace"])


@torch.inference_mode()
def replay(root: Path, out: Path, realtime: bool) -> None:
    progress(out, stage="Checking transfer")
    lock = json.loads((out / "lock.json").read_bytes())
    parent, encoder = initialize(root)
    if (
        digest(SPEC) != lock["policy"]
        or fingerprint(encoder) != lock["encoder"]
        or fingerprint(parent) != lock["parent"]
    ):
        raise ValueError("Changed training contract")
    models_by_arm = heads(root, out, lock)
    banks = assessment(root, out)
    inputs = {k: compass_inputs(b.series[:, :21], encoder) for k, b in banks.items()}
    result = compare_streams(
        out,
        {k: (encoder, v) for k, v in models_by_arm.items()},
        banks,
        realtime,
        extra={k: v[0][:, 174:] for k, v in inputs.items()},
    )
    if result["n"] != 9218 + len(banks["unseen"].flights):
        raise ValueError("Changed clocks")
    checks = {}
    climbs: dict = {}
    symmetry: dict = {}
    counts = {k: len({name.split("/")[0] for name in b.flights}) for k, b in banks.items()}
    for key, arms in result["scores"].items():
        baseline = original(root, key)
        climbs[key] = {}
        symmetry[key] = {}
        for name, head in models_by_arm.items():
            rows = aligned(out / name / (key + "-attention.jsonl"), arms[name]["trace"], baseline)
            if name == "native" and baseline is not None and rows != baseline:
                raise ValueError("Original model predictions changed")
            baseline = rows
            climbs[key][name] = climb_breakdown(rows)
            symmetry[key][name] = consistency(head, *inputs[key], rows)
        checks[key] = (
            realtime
            and all(
                climbs[key]["trained"][mode]["start"]["n"] > 0 for mode in ("fixed", "adaptive")
            )
            and forecast_gate(
                "transfer" if key == "unseen" else key,
                arms["trained"],
                arms["native"],
                arms["pooled"],
                climbs[key]["trained"],
                counts[key],
            )
        )
    if (
        set(checks) != set(banks)
        or fingerprint(encoder) != lock["encoder"]
        or any(
            fingerprint(v) != lock["trained" if k == "trained" else "reference"]["hash"]
            for k, v in models_by_arm.items()
        )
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
            consistency=symmetry,
            weights=lock,
            vehicles=counts,
            receipts={
                k: digest(out / (k + ".json"))
                for k in ("fresh", "transfer", "independent", "unseen")
            },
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
