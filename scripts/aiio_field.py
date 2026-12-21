"""Decode the pinned raw AI-IO flight release without interpolated file splits.

Requires mcap 1.7.0 and mcap-ros2-support 0.7.0 only for the offline import.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/inertial-transfer.json"
ODOM, IMU, MOTOR = "/odom/global", "/mavros/imu/data", "/mavros/esc"
RELEASE = "499f7d6946914fd01a3f2da9f051d91a81c2f9655cea558a40cfb2dab169845d"


def members() -> dict[str, tuple[str, str]]:
    expected = {}
    for speed in ("high", "medium", "low"):
        for i in range(1, 5):
            expected[f"manual/{speed}/seq_{i}"] = "train" if i < 4 else "manual"
    for kind in ("updown_eight", "updown_circle", "eight", "circle", "random"):
        for i in (1, 3):
            expected[f"{kind}/spd_{i}"] = "pattern"
    return {
        f"datasets/our2/indoor/{k}/ros2bag.mcap": ("aiio-" + k.replace("/", "-"), v)
        for k, v in expected.items()
    }


def latest(
    log: np.ndarray, sensor: np.ndarray, grid: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """Indices into the original messages, rejecting missing or stale observations."""
    if (
        not len(log)
        or not len(grid)
        or log.shape != sensor.shape
        or limit < 0
        or any(a.ndim != 1 or a.dtype != np.int64 for a in (log, sensor, grid))
        or (np.diff(grid) <= 0).any()
    ):
        raise ValueError("Bad nanosecond clocks")
    available = np.maximum(log, sensor)
    order = available.argsort(kind="stable")
    stamps = sensor[order]
    # Resolve out-of-order arrivals without revising any earlier grid point.
    newest = np.maximum.accumulate(stamps)
    first = np.maximum.accumulate(np.where(newest == stamps, np.arange(len(log)), 0))
    last = available[order].searchsorted(grid, side="right") - 1
    index = order[first[last.clip(min=0)]]
    return index, (last >= 0) & (grid - sensor[index] <= limit)


def decode(raw: bytes) -> dict[str, np.ndarray]:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    reader = make_reader(io.BytesIO(raw), decoder_factories=[DecoderFactory()], validate_crcs=True)
    rows: dict[str, list[tuple]] = {name: [] for name in (ODOM, IMU, MOTOR)}

    def stamp(header) -> int:
        return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)

    for _, ch, msg, r in reader.iter_decoded_messages(topics=list(rows), log_time_order=False):
        if ch.topic == ODOM:
            q = r.pose.pose.orientation
            v = r.twist.twist.linear
            rows[ODOM].append((msg.log_time, stamp(r.header), v.x, v.y, v.z, q.w, q.x, q.y, q.z))
        elif ch.topic == IMU:
            w = r.angular_velocity
            a = r.linear_acceleration
            rows[IMU].append((msg.log_time, stamp(r.header), w.x, w.y, w.z, a.x, a.y, a.z))
        elif ch.topic == MOTOR:
            if len(r.esc_status) != 4:
                raise ValueError("Expected four measured motor speeds")
            rows[MOTOR].append(
                (
                    msg.log_time,
                    max(stamp(m.header) for m in r.esc_status),
                    *(m.rpm for m in r.esc_status),
                )
            )
    signals: dict[str, np.ndarray] = {}
    for name, key in [(ODOM, "odom"), (IMU, "imu"), (MOTOR, "rpm")]:
        if not rows[name]:
            raise ValueError(f"Missing {key}")
        a, b, *values = zip(*rows[name], strict=True)
        signals[key + "_clock"] = np.array([a, b], dtype=np.int64)
        signals[key] = np.asarray(values, dtype=np.float32).T
        if not np.isfinite(signals[key]).all():
            raise ValueError("Invalid numeric value")
    return signals


def prepare(path: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != RELEASE or json.loads(SPEC.read_bytes())["sha256"] != RELEASE:
        raise ValueError("Unexpected AI-IO release")
    expected = members()
    catalog = {}
    seen = set()
    with TemporaryDirectory(dir=out.parent) as work, tarfile.open(path, "r|gz") as archive:
        folder = Path(work) / "raw"
        folder.mkdir()
        for entry in archive:
            if not entry.name.endswith(".mcap"):
                continue
            if (
                entry.name not in expected
                or not entry.isfile()
                or not 1 <= entry.size <= 160_000_000
            ):
                raise ValueError("Unexpected flight member")
            key, role = expected.pop(entry.name)
            src = archive.extractfile(entry)
            if src is None:
                raise ValueError("Missing content")
            raw = src.read()
            sha = sha256(raw).hexdigest()
            if len(raw) != entry.size or sha in seen:
                raise ValueError("Truncated or duplicate flight")
            seen.add(sha)
            data = decode(raw)
            target = folder / (key + ".npz")
            np.savez(target, **data)
            counts = {s: len(data[s]) for s in ("imu", "odom", "rpm")}
            catalog[key] = dict(
                role=role,
                file=entry.name,
                source=sha,
                sha256=sha256(target.read_bytes()).hexdigest(),
                counts=counts,
            )
            print(json.dumps(dict(imported=key, counts=counts, total=len(catalog))), flush=True)
        if expected:
            raise ValueError("Missing raw flight")
        (folder / "catalog.json").write_text(
            json.dumps(dict(archive=RELEASE, records=catalog), indent=2, sort_keys=True)
        )
        folder.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.directory)
