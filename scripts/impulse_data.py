"""Aligned instrument histories for the held-out PX4 flight cohort."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor

from .aiio_field import latest
from .dynamics_trial import Bank
from .inertial_stream import Stream, Windows, arrivals, join, summarize
from .public_flight import PLAN, SENSOR, TOPICS, hardware, selection, tracks
from .recorded_eval import rotation_matrix
from .recorded_words import digest
from .ulog_field import columns, stamps
from .util_field import motion_keys

SPEC = PLAN.with_name("flight-impulse.json")


def imu_at(
    d: dict, q: dict, grid: np.ndarray, *, detailed: bool = False
) -> tuple[Tensor, np.ndarray]:
    t = stamps(d)
    att = stamps(q)
    quat, ok = latest(att, att, grid, 100000)
    rot = rotation_matrix(torch.from_numpy(columns(q, [f"q[{i}]" for i in range(4)])).float())[quat]
    delta = d["accelerometer_timestamp_relative"].astype(np.int64)
    values = []
    clock = []
    for key, source, clip in (
        ("gyro_rad", t, "gyro_clipping"),
        ("accelerometer_m_s2", t + delta, "accelerometer_clipping"),
    ):
        index, valid = latest(t, source, grid, 50000)
        if detailed:
            clock.append(arrivals(index))
        body = columns(d, [f"{key}[{i}]" for i in range(3)])[index]
        ok &= valid & (d[clip][index] == 0) & np.isfinite(body).all(1)
        if key == "accelerometer_m_s2":
            ok &= delta[index] != 2147483647
        ned = (rot @ torch.from_numpy(body).float().unsqueeze(2)).squeeze(-1)
        if key == "accelerometer_m_s2":
            ned[:, 2] += 9.81
        values.append(ned[:, [1, 2, 0]] * ned.new_tensor([1, -1, -1]))
    return torch.cat(values + clock, 1), ok


def instrument_windows(path: Path, *, detailed: bool = False) -> dict[str, Windows]:
    with np.load(path, allow_pickle=False) as f:
        a, q, land, status, d = [
            {key: f[f"{i}_{key}"] for key in keys.split()}
            for i, keys in enumerate([*TOPICS.values(), SENSOR])
        ]
    parts = {}
    for segment, (grid, samples) in enumerate(tracks(a, q, land, status)):
        # At a one-second stride each observed IMU prefix ends at its own forecast origin.
        count = (len(grid) - 21) // 20
        ticks = grid[0] + np.arange(1, 200 * count + 1, dtype=np.int64) * 5000
        sensor, ok = imu_at(d, q, ticks, detailed=detailed)
        features = summarize(sensor.view(count, 20, 10, -1))
        series = samples[torch.arange(count)[:, None] * 20 + torch.arange(41)]
        valid = ok.reshape(count, 200).all(1)
        for i, j in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
            parts[f"{path.stem}/{segment}/{i}"] = Windows(
                series[i:j], features[i:j], torch.empty((int(j - i), 0))
            )
    return parts


def fresh(root: Path, other: list[Bank]) -> tuple[Stream, dict]:
    folder = root / "external/impulse24"
    candidate = folder / "selection.json"
    policy = json.loads(SPEC.read_bytes())
    if digest(candidate) != policy["selection"]:
        raise ValueError("Changed transfer roster")
    plan = selection(root / "external/px4open23", reserve=candidate)
    return measured(folder, plan, "transfer", other, count=32)


def measured(
    folder: Path,
    plan: list[dict],
    split: str,
    other: list[Bank],
    *,
    count: int,
    detailed: bool = False,
) -> tuple[Stream, dict]:
    if split not in ("train", "transfer"):
        raise ValueError("Unknown cohort")
    seen = set().union(*(motion_keys(b) for b in other))
    parts = {}
    receipts: dict[str, dict] = {}
    for row in plan:
        if row["partition"] != split:
            continue
        key = sha256(row["log_id"].encode()).hexdigest()[:16]
        path = folder / split / (key + ".npz")
        receipt = path.with_suffix(".json")
        entry = json.loads(receipt.read_bytes())
        if (
            entry["id"] != key
            or entry["source"] != "https://review.px4.io/plot_app?log=" + row["log_id"]
            or entry["partition"] != split
            or entry["group"] != row["group"]
            or key in receipts
        ):
            raise ValueError("Bad attribution")
        receipts[key] = meta = dict(n=0, receipt=digest(receipt), group=row["group"])
        if "excluded" in entry:
            if path.exists() or "payload" in entry:
                raise ValueError("Ambiguous receipt")
            meta.update(excluded=entry["excluded"])
            continue
        if (
            not hardware(entry["hardware"], entry["hitl"])
            or not 0 < entry["size"] <= 64 << 20
            or not re.fullmatch("[a-f0-9]{64}", entry["sha"])
            or digest(path) != entry["payload"]
        ):
            raise ValueError("Invalid payload")
        try:
            kept = instrument_windows(path, detailed=detailed)
        except ValueError as e:
            if str(e) not in ("Invalid orientation", "Invalid publication times"):
                raise
            meta.update(excluded=str(e))
            continue
        if not kept:
            meta.update(excluded="No aligned airborne observations")
            continue
        b = join(kept)
        keys = motion_keys(Bank(b.data.series, torch.empty(0), b.flights))
        if seen & keys:
            raise ValueError("Overlapping motion")
        seen.update(keys)
        parts.update(kept)
        meta.update(
            n=len(b.flights), segments=len(kept), sha=entry["sha"], payload=entry["payload"]
        )
    if len(receipts) != count or not parts:
        raise ValueError("Missing reserved aircraft")
    return join(parts), receipts
