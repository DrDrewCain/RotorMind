"""Validate a frozen PX4 Flight Review selection and extract causal flight windows."""

from __future__ import annotations
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .context_trial import SPEC
from .dynamics_trial import Bank, pack
from .recorded_words import digest
from .tilt_flight import px4_normal
from .ulog_field import columns, stamps, intact_attitude
from .util_field import motion_keys

PLAN = SPEC.with_name("public-flight.json")
GROUPS = ("takeoff_landing", "offboard", "altitude", "position")
SENSOR = "timestamp gyro_rad[0] gyro_rad[1] gyro_rad[2] accelerometer_timestamp_relative accelerometer_m_s2[0] accelerometer_m_s2[1] accelerometer_m_s2[2] accelerometer_clipping gyro_clipping"
TOPICS = {
    "vehicle_local_position": "timestamp vx vy vz v_xy_valid v_z_valid vxy_reset_counter vz_reset_counter",
    "vehicle_attitude": "timestamp q[0] q[1] q[2] q[3] quat_reset_counter",
    "vehicle_land_detected": "timestamp landed",
    "vehicle_status": "timestamp hil_state is_vtol vehicle_type arming_state",
}


def hardware(hw: str, hitl: int | None) -> bool:
    return bool(
        hitl == 0
        and re.fullmatch("[A-Z0-9_-]{2,64}", hw)
        and not any(w in hw for w in ("SITL", "SIM", "POSIX", "HITL", "GAZEBO"))
    )


def check_status(s: dict) -> None:
    if (
        not ((s["hil_state"] == 0) & (s["is_vtol"] == 0) & (s["vehicle_type"] == 1)).all()
        or 2 not in s["arming_state"]
    ):
        raise ValueError("Unverified hardware flight")


def save_reference(path: Path, fields: dict[str, np.ndarray], origin: int) -> dict:
    """Optional post-score labels. Missing or invalid clocks never remove a flight."""
    names = [f"velocity[{i}]" for i in range(3)]
    if "timestamp" not in fields or not all(name in fields for name in names):
        return {}
    t = fields["timestamp"].astype("int64") - origin
    if (
        t.ndim != 1
        or not len(t)
        or (np.diff(t) <= 0).any()
        or any(fields[k].shape != t.shape for k in names)
    ):
        return {}
    with path.open("xb") as dest:
        np.savez_compressed(dest, t=t, v=np.column_stack([fields[k] for k in names]))
    return dict(reference=digest(path))


def extract(
    raw: bytes, out: Path, *, instruments: bool = False, reference: Path | None = None
) -> dict:
    """Reduce a public ULog locally. No GPS, pilot data or absolute timestamps."""
    import io
    from pyulog import ULog

    if len(raw) > 64 << 20 or not raw.startswith(b"ULog\x01\x12\x35"):
        raise ValueError("Invalid ULog")
    topics = {**TOPICS, "sensor_combined": SENSOR} if instruments else TOPICS
    names = list(topics)
    if reference is not None:
        if reference.parent.resolve() == out.parent.resolve():
            raise ValueError("Keep labels separate from model observations")
        if reference.exists():
            raise FileExistsError(reference)
        names.append("trajectory_setpoint")
    u = ULog(io.BytesIO(raw), message_name_filter_list=names)
    hw = str(u.msg_info_dict.get("ver_hw", "")).upper()
    hitl = u.initial_parameters.get("SYS_HITL")
    if u.file_corruption or not hardware(hw, hitl):
        raise ValueError("Corrupt or simulated flight")
    check_status(u.get_dataset("vehicle_status").data)
    data = {
        f"{i}_{name}": u.get_dataset(topic).data[name]
        for i, (topic, names) in enumerate(topics.items())
        for name in names.split()
    }
    if not (data["2_landed"] == 0).any():
        raise ValueError("No airborne data")
    t0 = min(int(data[f"{i}_timestamp"][0]) for i in range(len(topics)))
    for i in range(len(topics)):
        key = f"{i}_timestamp"
        data[key] = data[key].astype("int64") - t0
    with out.open("xb") as f:
        np.savez_compressed(f, **data)
    extra = {}
    if reference is not None:
        refs = [v for v in u.data_list if v.name == "trajectory_setpoint" and v.multi_id == 0]
        if len(refs) == 1:
            extra = save_reference(reference, refs[0].data, t0)
    return dict(
        hardware=hw,
        hitl=0,
        sha=sha256(raw).hexdigest(),
        size=len(raw),
        payload=digest(out),
        **extra,
    )


def tracks(
    a: dict, q: dict, land: dict, status: dict, *, include_ground: bool = False
) -> list[tuple[np.ndarray, Tensor]]:
    check_status(status)
    if not intact_attitude(q):
        raise ValueError("Invalid orientation")
    t, att, flags, states = map(stamps, (a, q, land, status))
    flag = flags.searchsorted(t, side="right") - 1
    state = states.searchsorted(t, side="right") - 1
    invalid = ~np.isin(land["landed"], (0, 1)) if include_ground else land["landed"] != 0
    ready = (flag >= 0) & (t - flags[flag] <= 1_100_000) & ~invalid[flag]
    ready &= (state >= 0) & (status["arming_state"][state] == 2)
    velocity = columns(a, ["vy", "vz", "vx"]) * np.array([1, -1, -1], dtype=np.float32)
    ready &= (a["v_xy_valid"] == 1) & (a["v_z_valid"] == 1) & np.isfinite(velocity).all(1)
    # Disarming breaks both clocks. Touchdown breaks the original airborne clock.
    ids = np.flatnonzero(ready)
    breaks = (np.diff(ids) != 1) | (np.diff(t[ids]) > 120000)
    for counter in (
        np.cumsum(invalid)[flag],
        np.cumsum(status["arming_state"] != 2)[state],
        a["vxy_reset_counter"],
        a["vz_reset_counter"],
    ):
        breaks |= np.diff(counter[ids]) != 0
    quat = columns(q, [f"q[{k}]" for k in range(4)])
    reset = np.cumsum(
        np.r_[False, (np.diff(q["quat_reset_counter"]) != 0) | (np.diff(att) > 120000)]
    )
    result = []
    for ix in np.split(ids, np.flatnonzero(breaks) + 1):
        if not len(ix) or t[ix[-1]] - t[ix[0]] < 2_000_000:
            continue
        grid = np.arange(t[ix[0]], t[ix[-1]] + 1, 50000, dtype=np.int64)
        j = t.searchsorted(grid, side="right") - 1
        up, fresh = px4_normal(att, quat, grid)
        good = np.flatnonzero(fresh.numpy() & ready[j] & (grid - t[j] <= 120000))
        epoch = reset[att.searchsorted(grid[good], side="right") - 1]
        boundary = (np.diff(good) != 1) | (np.diff(epoch) != 0)
        samples = torch.cat([torch.as_tensor(velocity[j], dtype=torch.float32), up], 1)
        for block in np.split(good, np.flatnonzero(boundary) + 1):
            if len(block) >= 41:
                result.append((grid[block], samples[block]))
    return result


def track_windows(ts: np.ndarray, samples: Tensor) -> tuple[np.ndarray, Tensor]:
    if len(ts) != len(samples):
        raise ValueError("Mismatched track clocks")
    idx = torch.arange(0, len(samples) - 40, 20)
    return ts[idx.numpy() + 20], samples[idx[:, None] + torch.arange(41)]


def trajectories(a: dict, q: dict, land: dict, status: dict) -> list[Tensor]:
    return [track_windows(ts, samples)[1] for ts, samples in tracks(a, q, land, status)]


def selection(
    folder: Path,
    *,
    reserve: Path | None = None,
    additional: Path | None = None,
    followup: Path | None = None,
    next_sample: Path | None = None,
    later: tuple[Path, ...] = (),
    training_tail: Path | None = None,
    position_tail: Path | None = None,
) -> list[dict]:
    if position_tail is not None and training_tail is None:
        raise ValueError("Check the earlier training vehicles first")
    if training_tail is not None and not later:
        raise ValueError("Check all reserved aircraft before extending training")
    if later and next_sample is None:
        raise ValueError("Missing first transfer cohort")
    if next_sample is not None and followup is None:
        raise ValueError("Check previous follow-up first")
    if followup is not None and additional is None:
        raise ValueError("Check additional aircraft first")
    policy = json.loads(PLAN.read_bytes())
    prior = folder.parent / "px4forecast" / "ATTRIBUTION.jsonl"
    catalog = folder / "catalog.json"
    chosen = folder / "selection.json"
    for k, p in (("prior", prior), ("catalog", catalog), ("selection", chosen)):
        if digest(p) != policy[k]:
            raise ValueError("Changed data selection")
    existing = {json.loads(row)["source_log_id"] for row in prior.read_text().splitlines()}
    entries = json.loads(catalog.read_bytes())
    seen = {r["vehicle"] for r in entries if r["log_id"] in existing}
    if len(existing) != 273 or len(seen) != 273 or "" in seen:
        raise ValueError("Missing prior aircraft")
    candidates = [
        r
        for r in entries
        if r["vehicle"]
        and r["mav_type"] == "Quadrotor"
        and r["rating"] in ("good", "")
        and not r["error_labels"]
        and 92 <= r["duration_s"] <= 196
        and r["log_date"] >= "2023-01-01"
        and r["airframe_type"] == "Quadrotor x"
    ]
    del entries
    buckets: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for r in sorted(
        candidates, key=lambda r: sha256(("RotorMind-motion23/" + r["log_id"]).encode()).digest()
    ):
        if r["vehicle"] in seen:
            continue
        modes = set(r["flight_modes"])
        for g, match in zip(GROUPS, ({17, 18}, {14}, {1}, {2}), strict=True):
            if modes & match:
                seen.add(r["vehicle"])
                buckets[g].append(
                    {
                        k: r[k]
                        for k in ("log_id", "vehicle", "log_date", "flight_modes", "duration_s")
                    }
                )
                break
    plan = [
        dict(
            **buckets[g][i],
            group=g,
            slot=i,
            partition="probe" if i == 0 else "train" if i <= 14 else "transfer",
        )
        for i in [*range(15), *range(29, 38)]
        for g in GROUPS
    ]
    if plan != json.loads(chosen.read_bytes()) or len({p["log_id"] for p in plan}) != 96:
        raise ValueError("Sampling rule mismatch")
    if reserve is not None:
        fresh = [
            dict(**buckets[g][i], group=g, slot=i, partition="transfer")
            for i in range(15, 23)
            for g in GROUPS
        ]
        if (
            len({p["vehicle"] for p in plan + fresh}) != 128
            or len({p["log_id"] for p in plan + fresh}) != 128
            or fresh != json.loads(reserve.read_bytes())
        ):
            raise ValueError("Reserved aircraft overlap")
        if additional is None:
            return fresh
        extra = [
            dict(**buckets[g][i], group=g, slot=i, partition="train" if i < 29 else "transfer")
            for i in [*range(23, 29), *range(38, 49)]
            for g in GROUPS
        ]
        combined = plan + fresh + extra
        if (
            len({p["vehicle"] for p in combined}) != 196
            or len({p["log_id"] for p in combined}) != 196
            or extra != json.loads(additional.read_bytes())
        ):
            raise ValueError("Additional aircraft overlap or roster changed")
        if followup is None:
            return extra
        holdout = [
            dict(**buckets[g][i], group=g, slot=i, partition="transfer")
            for i in range(49, 59)
            for g in GROUPS
        ]
        if (
            len({p["vehicle"] for p in combined + holdout}) != 236
            or len({p["log_id"] for p in combined + holdout}) != 236
            or holdout != json.loads(followup.read_bytes())
        ):
            raise ValueError("Unexpected follow-up aircraft")
        if next_sample is None:
            return holdout
        all_rows = combined + holdout
        for j, sheet in enumerate((next_sample, *later)):
            first = 59 + 6 * j
            if any(len(buckets[g]) < first + 6 for g in GROUPS):
                raise ValueError("Insufficient independent aircraft")
            final = [
                dict(**buckets[g][i], group=g, slot=i, partition="transfer")
                for i in range(first, first + 6)
                for g in GROUPS
            ]
            all_rows.extend(final)
            if (
                len({p["vehicle"] for p in all_rows}) != len(all_rows)
                or len({p["log_id"] for p in all_rows}) != len(all_rows)
                or final != json.loads(sheet.read_bytes())
            ):
                raise ValueError("Unexpected transfer selection")
        for g, reservation in (("takeoff_landing", training_tail), ("position", position_tail)):
            if reservation is None:
                continue
            n = len(buckets[g])
            tail = [
                dict(**buckets[g][i], group=g, slot=i, partition="train") for i in range(n - 24, n)
            ]
            all_rows.extend(tail)
            if (
                len({p["vehicle"] for p in all_rows}) != len(all_rows)
                or len({p["log_id"] for p in all_rows}) != len(all_rows)
                or tail != json.loads(reservation.read_bytes())
            ):
                raise ValueError("Training aircraft overlap or roster changed")
        return final
    if additional is not None:
        raise ValueError("Check prior reservations before adding aircraft")
    return plan


def read_tracks(path: Path, *, include_ground: bool = False) -> list[tuple[np.ndarray, Tensor]]:
    with np.load(path, allow_pickle=False) as f:
        a, q, land, s = [
            {name: f[f"{i}_{name}"] for name in names.split()}
            for i, names in enumerate(TOPICS.values())
        ]
    return tracks(a, q, land, s, include_ground=include_ground)


def read_windows(path: Path) -> list[Tensor]:
    return [track_windows(ts, samples)[1] for ts, samples in read_tracks(path)]


def cohort(
    folder: Path,
    plan: list[dict],
    split: str,
    others: list[Bank],
    *,
    followup: bool = False,
    next_sample: bool = False,
    training_extension: bool = False,
    include_ground: bool = False,
) -> tuple[Bank, dict]:
    if training_extension and split != "train":
        raise ValueError("Extension is for training only")
    if next_sample and followup:
        raise ValueError("Choose a single transfer cohort")
    if (followup or next_sample) and split != "transfer":
        raise ValueError("Reserved for evaluation")
    if split not in ("train", "transfer"):
        raise ValueError("Probes cannot enter the trial")
    seen = set().union(*(motion_keys(b) for b in others))
    parts = {}
    audit: dict[str, dict] = {}
    for row in plan:
        if row["partition"] != split:
            continue
        key = sha256(row["log_id"].encode()).hexdigest()[:16]
        receipt = folder / split / (key + ".json")
        path = receipt.with_suffix(".npz")
        entry = json.loads(receipt.read_bytes())
        if (
            entry["id"] != key
            or entry["source"] != "https://review.px4.io/plot_app?log=" + row["log_id"]
            or entry["partition"] != split
            or entry["group"] != row["group"]
            or key in audit
        ):
            raise ValueError("Mismatched receipt")
        audit[key] = meta = dict(receipt=digest(receipt), group=row["group"], n=0)
        if "excluded" in entry:
            if path.exists() or "payload" in entry:
                raise ValueError("Ambiguous exclusion")
            meta.update(excluded=entry["excluded"])
            continue
        if (
            not hardware(entry["hardware"], entry["hitl"])
            or not 0 < entry["size"] <= 64 << 20
            or not re.fullmatch("[a-f0-9]{64}", entry["sha"])
            or digest(path) != entry["payload"]
        ):
            raise ValueError("Unverified log")
        try:
            tracks = (
                [
                    track_windows(ts, samples)[1]
                    for ts, samples in read_tracks(path, include_ground=True)
                ]
                if include_ground
                else read_windows(path)
            )
        except ValueError as exc:
            if str(exc) not in ("Invalid publication times", "Invalid orientation"):
                raise
            meta.update(excluded=str(exc))
            continue
        if not tracks:
            meta.update(
                excluded=(
                    "No contiguous armed windows"
                    if include_ground
                    else "No contiguous airborne windows"
                )
            )
            continue
        rows = {f"{key}/{i}": (s, s.new_empty(len(s), 0)) for i, s in enumerate(tracks)}
        b = pack(rows)
        keys = motion_keys(b)
        if keys & seen:
            raise ValueError("Repeated motion across flights")
        seen.update(keys)
        parts.update(rows)
        meta.update(
            n=len(b.flights), segments=len(rows), sha=entry["sha"], payload=entry["payload"]
        )
    expected = (
        24
        if (next_sample or training_extension)
        else 40 if followup else (56 if split == "train" else 36)
    )
    if len(audit) != expected or not parts:
        raise ValueError("Incomplete selection")
    return pack(parts), audit
