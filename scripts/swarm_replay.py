"""Route-free, pre-update evaluation on the real CoreSense inspection flights.

García Patiño Lenza et al., CC BY 4.0, doi:10.5281/zenodo.23243295.
Only measured earth-frame poses are read. Velocities are trailing 100 ms
differences, not the body-frame twist, controls, waypoints or assignment.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import cast
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from .recorded_words import digest

SOURCES = {
    "panel_failure": "1f5b4433c426a4401845203577232199587d76ac09062e0ae45646ee2981a1a9",
    "compound_failure": "d9978a3ac5764f5d5cacdf0a15998899e7e316b36bc2f329d0d6b45747c045d2",
    "coverage": "f08b07fdecfb3f4eaed08b9322832bbd56f2fa2035fc04d425046cf7e98073a0",
}


def archives(folder: Path, keys: list[str] | None = None) -> list[Path]:
    paths = []
    if keys is None:
        keys = list(SOURCES)
    if not keys or not set(keys) <= SOURCES.keys() or len(set(keys)) != len(keys):
        raise ValueError("Unknown or duplicate CoreSense source")
    for key in keys:
        path = folder / f"real_3drone_{key}_rosbags.zip"
        if not path.is_file() or digest(path) != SOURCES[key]:
            raise ValueError(f"Missing or changed CoreSense archive: {key}")
        paths.append(path)
    return paths


def trajectories(t: np.ndarray, position: np.ndarray) -> Iterator[Tensor]:
    if (
        t.ndim != 1
        or len(t) < 2
        or position.shape != (len(t), 3)
        or not np.isfinite(position).all()
        or t.dtype != np.int64
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("Expected finite positions and strictly increasing ns timestamps")
    xyz = position[:, [0, 2, 1]] * np.array([1, 1, -1])
    for ids in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 30_000_000) + 1):
        ns = t[ids] - t[ids[0]]
        if ns[-1] < 2_300_000_000:
            continue
        grid = np.arange(0, ns[-1] + 1, 100_000_000, dtype=np.int64)
        # Last measurement available at each tick. Never interpolate through a future frame.
        pick = ids[np.searchsorted(ns, grid, side="right") - 1]
        dt = np.diff(t[pick]) * 1e-9
        velocity = np.diff(xyz[pick], axis=0) / dt[:, None]
        now = np.arange(3, len(pick), 10)
        yield torch.tensor(
            np.c_[xyz[pick[now]], velocity[now - 1], velocity[now - 3]], dtype=torch.float32
        )


def read_track(con: sqlite3.Connection, drone: int) -> tuple[np.ndarray, np.ndarray]:
    from rosbags.typesys import Stores, get_typestore

    from rosbags.typesys.stores.ros2_humble import geometry_msgs__msg__PoseStamped as PoseStamped

    store = get_typestore(Stores.ROS2_HUMBLE)
    topic = f"/drone{drone}/self_localization/pose"
    rows = con.execute(
        "SELECT m.data FROM topics t INNER JOIN messages m ON m.topic_id=t.id "
        "WHERE t.name=? AND t.type=? AND t.serialization_format=? ORDER BY m.timestamp,m.id",
        (topic, "geometry_msgs/msg/PoseStamped", "cdr"),
    )
    stamps = []
    coords = []
    for (blob,) in rows:
        msg = cast(PoseStamped, store.deserialize_cdr(blob, "geometry_msgs/msg/PoseStamped"))
        if msg.header.frame_id != "earth":
            raise ValueError("Expected earth coordinates")
        stamp = msg.header.stamp
        stamps.append(stamp.sec * 1_000_000_000 + stamp.nanosec)
        p = msg.pose.position
        coords.append((p.x, p.y, p.z))
    return np.asarray(stamps, dtype=np.int64), np.asarray(coords, dtype=np.float64)


def flights(paths: list[Path]) -> Iterator[tuple[str, list[Tensor]]]:
    seen: dict[str, str] = {}
    for path in paths:
        with ZipFile(path) as f:
            bags = sorted(name for name in f.namelist() if name.endswith(".db3"))
            if not bags:
                raise ValueError("Archive has no flight")
            for name in bags:
                with closing(sqlite3.connect(":memory:")) as db:
                    db.deserialize(f.read(name))
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA query_only=ON")
                    for drone in range(3):
                        t, pos = read_track(db, drone)
                        key = f"{Path(name).stem}-D{drone}"
                        fingerprint = sha256(t.tobytes() + pos.tobytes()).hexdigest()
                        if key in seen and seen[key] != fingerprint:
                            raise ValueError("Conflicting drone recordings")
                        if fingerprint in seen.values():
                            continue
                        segments = list(trajectories(t, pos))
                        if not segments:
                            raise ValueError("No contiguous samples in " + key)
                        seen[key] = fingerprint
                        yield key, segments
