"""Route-free flight replay from the physical logs at doi:10.5281/zenodo.14586487.

Require the original Dataset.zip and rosbags. Pose jumps are reported before
any forecasts. Clock-only results include jumps. A second diagnostic resets
on impossible steps as well, and cannot qualify a model for promotion.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, cast
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from .flight_jepa import load_shadow
from .online_direction import forecast
from .recorded_direction import score
from .recorded_words import digest

ARCHIVE = "4bb49471e61ead366cbec2facd2f3e830fa12d4991d8eefaaedbb6b251ac191f"
CHECKPOINT = "032a8d3b4c73f634beb6441f7ee56b2cc6e83d51f121f7e472482f4190cc8bcf"
COUNTS = {"manual": 20, "auto": 15, "indoor": 8, "outdoor": 1}


def read(path: Path, group: str) -> tuple[np.ndarray, np.ndarray]:
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    from rosbags.typesys.stores.ros1_noetic import nav_msgs__msg__Odometry as Odometry

    topic = "/vrpn_client_node/" + ("manualdrone" if group == "manual" else "flipdrone") + "/pose"
    if group == "outdoor":
        topic = "/ekf_quat/ekf_odom"
    store = get_typestore(Stores.ROS1_NOETIC)
    times = []
    positions = []
    with Reader(path) as reader:
        channels = [
            c
            for c in reader.connections
            if c.topic == topic and c.msgtype == "nav_msgs/msg/Odometry"
        ]
        if len(channels) != 1:
            raise ValueError("Missing or duplicate vehicle pose")
        for c, _, data in reader.messages(connections=channels):
            message = cast(Odometry, store.deserialize_ros1(data, c.msgtype))
            stamp = message.header.stamp
            p = message.pose.pose.position
            times.append(stamp.sec * 10**9 + stamp.nanosec)
            positions.append((p.x, p.z, -p.y))
    return np.array(times, dtype=np.int64), np.array(positions, dtype=np.float64)


def in_order(t: np.ndarray) -> np.ndarray:
    """Drop late arrivals in log order. Sorting by sensor time would reveal them early."""
    if t.ndim != 1 or t.dtype != np.int64 or not len(t):
        raise ValueError("Need sensor timestamps")
    return np.asarray(np.r_[True, t[1:] > np.maximum.accumulate(t[:-1])])


def quality(t: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or len(t) < 2
        or (np.diff(t) <= 0).any()
        or xyz.shape != (len(t), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid poses or non-monotonic clock")
    dt = np.diff(t)
    delta = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    return dt > 30_000_000, (delta > 0.5) | (delta > 40 * dt * 1e-9)


def segments(t: np.ndarray, xyz: np.ndarray, *, split_jumps: bool) -> Iterator[Tensor]:
    gap, jump = quality(t, xyz)
    breaks = (gap | jump) if split_jumps else gap
    for ids in np.split(np.arange(len(t)), np.flatnonzero(breaks) + 1):
        if len(ids) < 3:
            continue
        ns = t[ids] - t[ids[0]]
        # Strict backward differences, never interpolating from the next frame.
        tick = np.arange(360_000_000, ns[-1] + 1, 1_000_000_000, dtype=np.int64)
        if len(tick) < 3:
            continue
        i = np.searchsorted(ns, tick, side="right") - 1
        j = np.searchsorted(ns, ns[i] - 150_000_000, side="right") - 1
        k = np.searchsorted(ns, ns[j] - 150_000_000, side="right") - 1
        if k.min() < 0 or np.any(np.abs(np.diff(ns[i]) - 1_000_000_000) > 30_000_000):
            raise ValueError("Incomplete one-second observation")

        def velocity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.asarray((xyz[ids[a]] - xyz[ids[b]]) * (1e9 / (ns[a] - ns[b]))[:, None])

        yield torch.tensor(np.c_[xyz[ids[i]], velocity(i, j), velocity(j, k)], dtype=torch.float32)


def archive(path: Path) -> Iterator[tuple[str, str, np.ndarray, np.ndarray, str]]:
    if digest(path) != ARCHIVE:
        raise ValueError("Expected original physical-flight release")
    counts: Counter[str] = Counter()
    with ZipFile(path) as z, TemporaryDirectory() as tmp:
        dest = Path(tmp) / "track.bag"
        for member in sorted(z.infolist(), key=lambda m: m.filename):
            name = member.filename
            if not name.endswith(".bag"):
                continue
            if name.startswith("human_competition/"):
                group = name.split("/")[2]
            elif name.startswith(("indoor_data/", "outdoor_data/")):
                group = name.split("_")[0]
            else:
                raise ValueError("Unexpected bag")
            if group not in COUNTS or member.file_size > 70000000:
                raise ValueError("Unknown group or oversized log")
            counts[group] += 1
            dest.write_bytes(z.read(member))
            t, xyz = read(dest, group)
            yield name, group, t, xyz, digest(dest)
    if counts != COUNTS:
        raise ValueError("Incomplete log set")


def compare(events: list[dict]) -> dict:
    return {key: score(events, key) for key in ("predicted", "jepa", "persistence")}


def run(root: Path, model: Path, source: Path, out: Path) -> None:
    torch.set_num_threads(1)
    if digest(model) != CHECKPOINT:
        raise ValueError("Expected preregistered motion JEPA")
    base = load_shadow(model, root)
    known = set(torch.load(model, weights_only=True, map_location="cpu")["hashes"].values())
    tracks = list(archive(source))
    meta: list[dict] = []
    for n, (name, group, t, xyz, h) in enumerate(tracks):
        keep = in_order(t)
        t, xyz = t[keep], xyz[keep]
        tracks[n] = name, group, t, xyz, h
        gap, jump = quality(t, xyz)
        content = sha256(t.tobytes() + xyz.tobytes()).hexdigest()
        if (
            h in known
            or content in known
            or any(t[0] <= r["end"] and t[-1] >= r["start"] for r in meta)
        ):
            raise ValueError("Repeated log or overlapping capture time")
        known.update((h, content))
        meta.append(
            dict(
                log=name,
                group=group,
                sha256=h,
                poses=content,
                start=int(t[0]),
                end=int(t[-1]),
                samples=len(t),
                dropped=int((~keep).sum()),
                gaps=int(gap.sum()),
                jumps=int(jump.sum()),
            )
        )
    out.mkdir(exist_ok=False)
    (out / "sources.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(epoch=0, train=0, validation=len(tracks))), flush=True)
    results = {}
    for mode in ("raw", "reset"):
        events: list[dict] = []
        with (out / (mode + ".jsonl")).open("x") as f:
            for n, (name, group, t, xyz, _) in enumerate(tracks, 1):
                for part, rows in enumerate(segments(t, xyz, split_jumps=mode == "reset")):
                    for event in forecast(rows, base):
                        entry = dict(log=name, group=group, part=part, **event)
                        events.append(entry)
                        f.write(json.dumps(entry, allow_nan=False) + "\n")
                f.flush()
                if mode == "raw" and events:
                    info = score(events, "predicted")
                    print(
                        json.dumps(
                            dict(
                                epoch=n,
                                epochs=len(tracks),
                                one_second=info["accuracy"],
                                macro=info["macroRecall"],
                            )
                        ),
                        flush=True,
                    )
        results[mode] = {"all": compare(events)}
        for subset in COUNTS:
            block = [e for e in events if e["group"] == subset]
            if block:
                results[mode][subset] = compare(block)
    report = dict(
        scores=results,
        model=CHECKPOINT,
        archive=ARCHIVE,
        counts=COUNTS,
        logs_with_jumps=sum(r["jumps"] > 0 for r in meta),
        qualified=False,
        reason="Outdoor odometry diverges and several indoor poses jump. Diagnostics only.",
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("euroc", "model", "archive", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.euroc, args.model, args.archive, args.out)
