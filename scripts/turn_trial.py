"""Matched trials on original and expanded clocks, with a separate turn head."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .flight_recall import report
from .inertial_replay import audit as audit_eth
from .px4_trial import audit, verify_windows
from .recorded_eval import TRAIN, VALIDATION, TEST
from .recorded_words import digest
from .sequence_flight import Batch, Window, fit_readout
from .sequence_trial import references, metrics, replay, predict
from .swarm_field import restore, MODELS
from .tilt_flight import TiltReadout, calibrate, prepare, regular
from .tilt_trial import euroc, px4
from .train_flight import directions
from .turn_flight import TurnReadout, expanded_window
from .world_adapter import fingerprint

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/turn-policy.json"
ARMS = ("sparse", "expanded", "turn")


def make(arm: str) -> TiltReadout:
    if arm not in ARMS:
        raise ValueError("Unknown comparison")
    return TurnReadout() if arm == "turn" else TiltReadout(True)


def expanded(
    folder: Path, keys: dict[str, np.ndarray], original: dict[str, Window]
) -> tuple[list[Window], int]:
    windows = []
    dropped = 0
    for key, anchors in keys.items():
        with np.load(folder / "data/flights" / (key + ".npz"), allow_pickle=False) as f:
            w, idx, count = expanded_window(
                f["velocity_timestamp_us"],
                f["velocity_value"],
                f["attitude_timestamp_us"],
                f["attitude_value"],
                anchors,
            )
        if any(
            not torch.equal(added[idx], old) for added, old in zip(w, original[key], strict=True)
        ):
            raise ValueError("Original training samples changed")
        windows.append(w)
        dropped += count
    return windows, dropped


def coverage(b: Batch) -> dict:
    now = directions(b.history[:, -1])
    y = directions(b.target[:, -1])
    return dict(
        n=len(y),
        changes=int((now != y).sum()),
        climbs=int((y == 3).sum()),
        climb_entries=int(((now != 3) & (y == 3)).sum()),
    )


def save(out: Path, key: str, value: dict) -> None:
    tmp = out / (key + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(out / (key + ".json"))


def train(root: Path, out: Path, *, terminal: bool = False) -> None:
    out.mkdir(exist_ok=False)
    folder = root / "external/px4forecast"
    audit_eth(root / "euroc", root / "external/eth-imu")
    splits = audit(folder)
    verify_windows(root, splits)
    prior = restore(root)["natural"]
    logs = euroc(root, TRAIN)
    axis = calibrate([(t.velocity, t.attitude) for t in logs.values()])
    eth = prepare([regular(t.velocity, t.attitude, axis, 10) for t in logs.values()], prior)
    original = px4(folder, splits["train"])
    sparse = prepare(list(original.values()), prior)
    extra, dropped = expanded(folder, splits["train"], original)
    dense = prepare(extra, prior)
    del extra
    dev = [
        prepare(
            [regular(t.velocity, t.attitude, axis, 200) for t in euroc(root, VALIDATION).values()],
            prior,
        ),
        prepare(list(px4(folder, splits["validation"]).values()), prior),
    ]
    counts = [len(g.target) for g in [eth, sparse, *dev]]
    if counts != [13613, 18552, 200, 4940] or not 18552 < len(dense.target) <= 32 * 128 * 80:
        raise ValueError("Training coverage or development split changed")
    selected = {}
    for arm in ARMS:
        net, epoch = fit_readout(
            [eth, sparse if arm == "sparse" else dense],
            dev,
            arm,
            lambda: make(arm),
            epochs=32,
            batches=128,
            per_group=80,
            sweep=True,
            terminal=terminal,
        )
        path = out / (arm + ".pt")
        torch.save(net.state_dict(), path)
        selected[arm] = dict(
            epoch=epoch,
            px4_seen=min(epoch * 128 * 80, len(sparse.target if arm == "sparse" else dense.target)),
            sha=digest(path),
            hash=fingerprint(net),
            parameters=sum(p.numel() for p in net.parameters()),
        )
    if fingerprint(prior) != MODELS["natural"]:
        raise ValueError("Frozen prior changed")
    save(
        out,
        "selection",
        dict(
            selected=selected,
            terminal=terminal,
            axis=axis.tolist(),
            development=counts[2:],
            coverage=dict(euroc=coverage(eth), sparse=coverage(sparse), expanded=coverage(dense)),
            stale_excluded=dropped,
            base=MODELS["natural"],
            policy=digest(POLICY),
        ),
    )


def passed(scores: dict, floor: int = 0) -> bool:
    m = scores["turn"]
    return bool(
        m["metrics_passed"]
        and m["adaptive"]["climbs"]
        and m["adaptive"]["correct"]
        >= max(
            floor,
            m["control"]["correct"],
            scores["sparse"]["adaptive"]["correct"],
            scores["expanded"]["adaptive"]["correct"],
        )
    )


def checked_policy(out: Path, meta: dict) -> Path:
    if meta["policy"] == digest(POLICY):
        return POLICY
    # The original run predates the terminal sensitivity analysis and equipment correction.
    original = out / "original-policy.json"
    if (
        meta.get("terminal")
        or meta["policy"] != "bc6c427ee130db9481d200054c36968b9baf213cdabb9daee5b81e92589d4a86"
        or digest(original) != meta["policy"]
    ):
        raise ValueError("Policy changed")
    return original


def evaluate(root: Path, out: Path) -> None:
    from .turn_field import external

    meta = json.loads((out / "selection.json").read_bytes())
    policy = json.loads(checked_policy(out, meta).read_bytes())
    if meta["base"] != MODELS["natural"]:
        raise ValueError("Policy or prior changed")
    nets = {}
    for arm in ARMS:
        net = make(arm).eval().requires_grad_(False)
        path = out / (arm + ".pt")
        if digest(path) != meta["selected"][arm]["sha"]:
            raise ValueError("Readout changed")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[arm] = net
    prior = restore(root)["natural"]
    audit_eth(root / "euroc", root / "external/eth-imu")
    records = {
        "euroc": {
            k: regular(t.velocity, t.attitude, torch.tensor(meta["axis"]), 200)
            for k, t in euroc(root, TEST).items()
        },
        "px4": px4(root / "external/px4forecast", audit(root / "external/px4forecast")["test"]),
    }
    fields, sources = external(root, policy["blackbird"])
    save(out, "sources", sources)
    scores: dict[str, dict] = {}
    for group, tracks in {**records, **fields}.items():
        batches = {k: prepare([w], prior) for k, w in tracks.items()}
        refs = references(root, group) if group in records else {}
        if group in records and refs.keys() != batches.keys():
            raise ValueError("Forecast inventory changed")
        scores[group] = {}
        for arm, model in nets.items():
            rows = []
            for key, b in batches.items():
                r = replay(key, b, model, 1, refs[key]) if refs else predict(key, b, model, 1)
                if r != predict(key, b, model, 1):
                    raise ValueError("Replay mismatch")
                rows.extend(r)
            if group in records and len(rows) != {"euroc": 448, "px4": 3630}[group]:
                raise ValueError("Forecast count changed")
            if group in fields and group != "blackbird":
                original = (root / "arpl-01" / f"{group}-tilt.jsonl").read_bytes().splitlines()
                for row, line in zip(rows, original, strict=True):
                    expected = json.loads(line)
                    if any(
                        row[k] != expected[k]
                        for k in ("file", "t", "now", "actual", "control", "control_online")
                    ):
                        raise ValueError("ARPL clocks or forecasts changed")
            trace = out / f"{group}-{arm}.jsonl"
            trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            scores[group][arm] = dict(
                **metrics(rows),
                trace=digest(trace),
                segments=len(tracks),
                sessions=len({k.split("/")[0] for k in tracks}),
            )
            value = scores[group][arm]["adaptive"]
            report(
                dataset=group + " / " + arm,
                n=len(rows),
                accuracy=value["accuracy"],
                changed=value["changed"],
            )
    if fingerprint(prior) != meta["base"] or any(
        fingerprint(net) != meta["selected"][k]["hash"] for k, net in nets.items()
    ):
        raise ValueError("Replay changed weights")
    gates = {
        k: passed(s, 249 if k == "euroc" else 0) and (k in records or s["turn"]["enough_support"])
        for k, s in scores.items()
    }
    save(
        out,
        "results",
        dict(
            **meta,
            scores=scores,
            gates=gates,
            sources=digest(out / "sources.json"),
            replay_identical=True,
            metrics_passed=all(gates.values()),
            deployed=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--mode", choices=("train", "score", "all"), default="all")
    cli.add_argument(
        "--terminal",
        action="store_true",
        help="Use final epoch for a full-coverage sensitivity analysis",
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.mode != "score":
        train(args.root, args.out, terminal=args.terminal)
    if args.mode != "train":
        evaluate(args.root, args.out)
