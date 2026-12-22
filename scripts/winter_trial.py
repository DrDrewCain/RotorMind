"""Held-out Pixhawk replay from the winter multi-camera tracking corpus, dataset 5.

Albl et al., https://arxiv.org/abs/2003.04784
https://github.com/CenekAlbl/drone-tracking-datasets (CC BY-NC-SA 4.0).
Use only local research copies. No images, geodetic coordinates or route inputs.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from pathlib import Path

import numpy as np
import torch

from .axis_extension import anchored
from .flight_recall import report
from .px4_trial import SECOND, clock
from .recorded_words import digest
from .sequence_flight import ARMS, prepare, sample
from .sequence_trial import metrics, replay, restore_readout
from .swarm_field import check_training, inventory, moving, predict, read_positions, restore
from .world_adapter import fingerprint

HEADER = "FMT,64,55,NKF1,QccCfffffffccce,TimeUS,Roll,Pitch,Yaw,VN,VE,VD,dPD,PN,PE,PD,GX,GY,GZ,OH"
POLICY = "e2fb51c61a5ad0b0d39c6bfcf51bc5c7efbe45749b6dbdb3293f9793f3479542"


def parse(lines: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = []
    events = []
    header = False
    for line in lines:
        if line.startswith("FMT,64,"):
            if header or line.strip() != HEADER:
                raise ValueError("Unexpected NKF1 field order")
            header = True
        elif line.startswith("NKF1,"):
            row = line.strip().split(",")
            if not header or len(row) != 16:
                raise ValueError("Missing NKF1 schema or fields")
            # Positions are used only for overlap checks.
            state.append([int(row[1]), *map(float, row[5:8]), *map(float, row[9:12])])
        elif line.startswith("EV,"):
            _, timestamp, code = line.strip().split(",")
            if code in ("10", "11"):
                events.append((code, int(timestamp)))
    if not state or [k for k, _ in events] != ["10", "11"]:
        raise ValueError("Expected one complete arming interval")
    a = np.array(state)
    stamps = a[:, 0].astype(np.int64)
    delta = np.diff(stamps)
    start, end = events[0][1], events[1][1]
    if (
        not np.isfinite(a).all()
        or not len(delta)
        or delta.min() <= 0
        or delta.max() > 50000
        or end - start < 2 * SECOND
        or end > stamps[-1]
        or start - stamps[0] < 11 * SECOND
    ):
        raise ValueError("Invalid measurements, gaps or arming clock")
    anchors = np.arange(start + SECOND, end - SECOND + 1, SECOND, dtype=np.int64)
    return stamps, a[:, 1:4], a[:, 4:], anchors


@torch.no_grad()
def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    rules = Path(__file__).resolve().parents[1] / "configs/replay/winter-policy.json"
    if digest(rules) != POLICY:
        raise ValueError("Unknown winter trial")
    policy = json.loads(rules.read_bytes())
    log = root / "external/rtk/dataset5/raw-data/drone_log/2021-01-19 15-52-28.log"
    folder = root / "seq-01"
    selection = folder / "selection.json"
    if digest(log) != policy["log"] or digest(selection) != policy["selection"]:
        raise ValueError("Source or model selection changed")
    meta = json.loads(selection.read_bytes())
    with log.open(encoding="ascii") as file:
        stamps, velocity, xyz, anchors = parse(file)
    ticks = np.arange(stamps[0], stamps[-1] + 1, 100000)
    pos = xyz[np.searchsorted(stamps, ticks, side="right") - 1]
    signatures = moving(pos[:, [1, 2, 0]] * [1, -1, -1])
    if not signatures:
        raise ValueError("No motion")
    check_training(root, signatures)
    for path in inventory(root / "external/uam")[0]:
        if signatures & moving(read_positions(path)[1]):
            raise ValueError("Overlap with earlier field data")
    stream, issue, age = clock(stamps, velocity, anchors)
    prior = restore(root)["natural"]
    batch = prepare([sample(stream, issue, step=10)], prior)
    ref = predict("winter", anchored(stream, issue), prior, prior)
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for arm in ARMS:
        net = restore_readout(folder, arm, meta)
        rows = replay("winter", batch, net, 1, ref)
        if (
            rows != replay("winter", batch, net, 1, ref)
            or fingerprint(net) != meta["selected"][arm]["hash"]
        ):
            raise ValueError("Unstable replay")
        for row, anchor in zip(rows, anchors, strict=True):
            row["issued_us"] = int(anchor)
            row["observed_us"] = int(
                stamps[np.searchsorted(stamps, anchor + SECOND, side="right") - 1]
            )
            if not anchor < row["observed_us"] <= anchor + SECOND:
                raise ValueError("Invalid outcome time")
        trace = out / (arm + ".jsonl")
        trace.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        scores[arm] = dict(**metrics(rows), trace=digest(trace))
        a = scores[arm]["adaptive"]
        report(
            dataset="Pixhawk winter / " + arm,
            n=len(rows),
            accuracy=a["accuracy"],
            changed=a["changed"],
        )
    if fingerprint(prior) != meta["base"]:
        raise ValueError("Frozen JEPA changed")
    long = scores["long"]
    passed = (
        long["enough_support"]
        and long["metrics_passed"]
        and long["adaptive"]["correct"] >= scores["short"]["adaptive"]["correct"]
    )
    result = dict(
        scores=scores,
        policy=policy,
        checkpoints=meta,
        rows=len(stamps),
        sessions=1,
        max_age_us=age,
        overlap=0,
        checked_windows=len(signatures),
        passed=passed,
        replay_identical=True,
        deployed=False,
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, allow_nan=False, indent=2))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
