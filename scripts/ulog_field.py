"""Replay measured PX4 velocity and orientation from Yu, Shen and Li's public ULogs.

Install pyulog==1.4.0 locally. Put the three original data directories under
external/multi-uav. The source revision and file hashes are in ulog-policy.json.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from .flight_recall import report
from .recorded_words import digest
from .sequence_flight import Window
from .sequence_trial import metrics, predict
from .swarm_field import check_training, moving, restore
from .tilt_flight import px4_normal, prepare
from .turn_trial import POLICY, ARMS, make, passed, save
from .world_adapter import fingerprint

SPEC = POLICY.with_name("ulog-policy.json")
TOPICS = ["vehicle_local_position", "vehicle_attitude", "vehicle_land_detected", "vehicle_status"]


def columns(a: dict, names: list[str]) -> np.ndarray:
    return np.stack([a[k] for k in names], axis=1)


def stamps(data: dict) -> np.ndarray:
    t = np.asarray(data["timestamp"], dtype=np.int64)
    if t.ndim != 1 or not len(t) or (np.diff(t) <= 0).any():
        raise ValueError("Invalid publication times")
    return t


def intact_attitude(q: dict) -> bool:
    quat = columns(q, [f"q[{k}]" for k in range(4)]).astype(np.float64)
    return bool(len(quat) and (np.abs(np.linalg.norm(quat, axis=1) - 1) <= 0.001).all())


def segments(a: dict, q: dict, land: dict) -> list[Window]:
    t, attitude, flags = map(stamps, (a, q, land))
    status = flags.searchsorted(t, side="right") - 1
    ready = (status >= 0) & (t - flags[status] <= 1_100_000) & (land["landed"][status] == 0)
    velocity = columns(a, ["vy", "vz", "vx"]) * np.array([1, -1, -1], dtype=np.float32)
    ready &= (a["v_xy_valid"] == 1) & (a["v_z_valid"] == 1) & np.isfinite(velocity).all(axis=1)
    # A short touchdown can happen even between two velocity messages.
    landings = np.cumsum(land["landed"] != 0)[status]
    ids = np.flatnonzero(ready)
    breaks = np.diff(ids) != 1
    breaks |= np.diff(t[ids]) > 120_000
    for x in (landings, a["vxy_reset_counter"], a["vz_reset_counter"]):
        breaks |= np.diff(x[ids]) != 0
    result = []
    quat = columns(q, [f"q[{k}]" for k in range(4)])
    for ix in np.split(ids, np.flatnonzero(breaks) + 1):
        if not len(ix) or t[ix[-1]] - t[ix[0]] < 2_000_000:
            continue
        grid = np.arange(t[ix[0]], t[ix[-1]] + 1, 50_000, dtype=np.int64)
        j = t.searchsorted(grid, side="right") - 1
        if not ready[j].all() or (grid - t[j] > 120_000).any():
            raise ValueError("Missing or stale observation")
        v = torch.as_tensor(velocity[j], dtype=torch.float32)
        normal, ok = px4_normal(attitude, quat, grid)
        ticks = torch.arange(20, len(v) - 20, 20)
        past = ticks[:, None] + torch.arange(-20, 1)
        future = ticks[:, None] + torch.arange(5, 21, 5)
        h = torch.cat((normal[past], v[past]), 1)
        y = v[future]
        if not torch.equal(h[1:, -1], y[:-1, -1]):
            raise ValueError("Feedback before measurement")
        result.append((h, torch.cat([ok[past], torch.ones_like(ok[past])], 1), y))
    return result


def inventory(root: Path, files: dict[str, str]) -> tuple[dict[str, Window], dict]:
    from pyulog import ULog

    folder = root / "external/multi-uav"
    if (
        version("pyulog") != "1.4.0"
        or len(files) != 20
        or len(set(files.values())) != 20
        or {p.relative_to(folder).as_posix() for p in folder.glob("*/*.ulg")} != files.keys()
    ):
        raise ValueError("ULog reader or source set changed")
    records = {}
    manifest: dict[str, dict] = {}
    seen: set[bytes] = set()
    for name, expected in files.items():
        p = folder / name
        if digest(p) != expected:
            raise ValueError("ULog changed")
        u = ULog(str(p), message_name_filter_list=TOPICS)
        item = manifest[name] = dict(sha256=expected, forecasts=0)
        if u.file_corruption:
            item["excluded"] = "corrupt"
            continue
        a, q, land, status = [u.get_dataset(k).data for k in TOPICS]
        if (status["hil_state"] != 0).any():
            item["excluded"] = "simulation"
            continue
        if not (land["landed"] == 0).any():
            item["excluded"] = "ground only"
            continue
        if not ((a["v_xy_valid"] == 1) & (a["v_z_valid"] == 1)).any():
            item["excluded"] = "invalid velocity"
            continue
        if not intact_attitude(q):
            item["excluded"] = "corrupt attitude"
            continue
        parts = segments(a, q, land)
        if not parts:
            item["excluded"] = "no complete interval"
            continue
        t = stamps(a)
        idx = t.searchsorted(np.arange(t[0], t[-1] + 1, 50_000), side="right") - 1
        xyz = columns(a, ["y", "z", "x"])[idx] * [1, -1, -1]
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid overlap coordinates")
        check = moving(xyz[::2]) | moving(xyz[1::2])
        if check & seen:
            raise ValueError("Repeated motion")
        seen.update(check)
        for i, w in enumerate(parts):
            records[f"{p.stem}/{i}"] = w
        item.update(forecasts=sum(len(w[0]) for w in parts), segments=len(parts))
    check_training(root, seen)
    return records, dict(files=manifest, moving_windows=len(seen))


def run(root: Path, trained: Path, out: Path) -> None:
    policy = json.loads(SPEC.read_bytes())
    prior = restore(root)["natural"]
    base = fingerprint(prior)
    meta = json.loads((trained / "selection.json").read_bytes())
    if not meta["terminal"] or meta["base"] != base or meta["policy"] != digest(POLICY):
        raise ValueError("Unregistered training run")
    nets = {}
    for arm in ARMS:
        net = make(arm).eval().requires_grad_(False)
        net.load_state_dict(
            torch.load(trained / (arm + ".pt"), map_location="cpu", weights_only=True)
        )
        if fingerprint(net) != policy["models"][arm]:
            raise ValueError("Unexpected model")
        nets[arm] = net
    out.mkdir(exist_ok=False)
    records, manifest = inventory(root, policy["files"])
    save(out, "sources", manifest)
    batches = {k: prepare([w], prior) for k, w in records.items()}
    scores = {}
    for arm, net in nets.items():
        events = []
        for name, b in batches.items():
            trace = predict(name, b, net, 1)
            if trace != predict(name, b, net, 1):
                raise ValueError("Unstable adaptive replay")
            events.extend(trace)
        path = out / (arm + ".jsonl")
        path.write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
        m = metrics(events)
        scores[arm] = dict(**m, trace=digest(path))
        report(
            dataset="ULog / " + arm,
            n=len(events),
            accuracy=m["adaptive"]["accuracy"],
            changed=m["adaptive"]["changed"],
        )
    if fingerprint(prior) != base or any(
        fingerprint(n) != policy["models"][k] for k, n in nets.items()
    ):
        raise ValueError("Replay changed weights")
    save(
        out,
        "results",
        dict(
            policy=digest(SPEC),
            selection=digest(trained / "selection.json"),
            sources=digest(out / "sources.json"),
            scores=scores,
            segments=len(records),
            files=len({k.split("/")[0] for k in records}),
            passed=passed(scores) and scores["turn"]["enough_support"],
            replay_identical=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trained", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.trained, args.out)
