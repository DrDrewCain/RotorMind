"""Pinned public flight input for direction-chain.json, local cache only."""

from __future__ import annotations
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.parse import quote
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import Tensor

from .dynamics_trial import Bank, pack
from .recorded_eval import rotation_matrix
from .recorded_words import digest
from .util_field import motion_keys

NANO = "nano-id09"
DJI = "phantom09"
RELEASES = {
    NANO: (
        "idsia-robotics/nanodrone-sysid-benchmark",
        "2d921b57d166fe2debe08a5d39bd07297c5abc39",
        "202763571c8a961314437f170d06fbd05d06b9206b1f435c719a4ff1615ef463",
    ),
    DJI: (
        "ansfl/Quadrotor-Dead-Reckoning-with-Multiple-Inertial-Sensors",
        "a1ab6a704eda671513a6ab05bc40ee1fdc13bb74",
        "43433b3472b5b1d1c33a98b6a1441dbce6340bd25179a481c6dce1aaf5d010a3",
    ),
}
HEADERS = {
    NANO: "t,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz,m1_rads,m2_rads,m3_rads,m4_rads,ax_body,ay_body,az_body",
    DJI: "time,distance(meters),speed(m/s), compass_heading(degrees), pitch(degrees), roll(degrees),height_above_takeoff(meters),North,East,Down",
}


def fetch(root: Path, source: str) -> None:
    """Fetch only the named numeric CSVs. The complete manifest must match before publishing the cache."""
    if source not in RELEASES:
        raise ValueError("Unknown source")
    root.mkdir(parents=True, exist_ok=True)
    cache = root / source
    if cache.exists():
        if digest(cache / "manifest.json") != RELEASES[source][2]:
            raise ValueError("Existing input directory does not match the requested release")
        for k, record in json.loads((cache / "manifest.json").read_bytes())["records"].items():
            csv = cache / (k + ".csv")
            if not csv.is_file() or digest(csv) != record["sha256"]:
                raise ValueError("Missing or changed cached CSV")
        return
    with TemporaryDirectory(dir=root) as tmp:
        d = Path(tmp) / source
        d.mkdir()
        download(d, source)
        d.rename(cache)


def download(d: Path, source: str) -> None:
    import requests

    repo, rev, expected = RELEASES[source]
    paths = {}
    if source == NANO:
        for task in ("chirp", "random", "square", "melon"):
            role = "test" if task == "melon" else "train"
            for i in range(1, 4 if role == "test" else 5):
                k = f"{task}_20251017_run{i}"
                paths[k] = f"data/{role}/{k}.csv"
    else:
        for group, n in [("Horizontal", 27), ("Vertical", 30), ("StraightLine", 4)]:
            for i in range(1, n + 1):
                # The upstream filenames include two right-to-left marks.
                prefix = "\u200f\u200f" if group == "Vertical" and i not in (1, 7, 8, 9, 30) else ""
                paths[f"{group}-{i:02}"] = f"{group}/{prefix}path_{i}/GT.csv"
    records = {}
    for k, file in paths.items():
        base = (
            "https://media.githubusercontent.com/media/"
            if source == NANO
            else "https://raw.githubusercontent.com/"
        )
        url = base + repo + "/" + rev + "/" + quote(file)
        with requests.get(url, timeout=30, stream=True, allow_redirects=False) as res:
            if res.status_code != 200:
                raise ValueError(f"Failed to fetch {k}: HTTP {res.status_code}")
            raw = res.raw.read(5_000_001, decode_content=True)
        if len(raw) > 5_000_000:
            raise ValueError("Unexpected file size")
        records[k] = dict(file=file, n=len(raw.splitlines()) - 1, sha256=sha256(raw).hexdigest())
        (d / (k + ".csv")).write_bytes(raw)
    manifest = json.dumps(
        dict(repository="https://github.com/" + repo, commit=rev, records=records),
        sort_keys=True,
        indent=2,
    )
    if sha256(manifest.encode()).hexdigest() != expected:
        raise ValueError("Unrecognized flight release")
    (d / "manifest.json").write_text(manifest)


def check(a: np.ndarray, n: int, hz: int) -> None:
    if a.ndim != 2 or a.shape[1] != n or len(a) < 2 * hz + 3 or not np.isfinite(a).all():
        raise ValueError("Incomplete recording")
    if not np.allclose(np.diff(a[:, 0]), 1 / hz, rtol=0, atol=1e-6):
        raise ValueError("Missing clock samples")


def nano(a: np.ndarray) -> Tensor:
    check(a, 21, 100)
    q = torch.tensor(a[::5][:, [7, 4, 5, 6]], dtype=torch.float64)
    normal = rotation_matrix(q)[:, :, 2]
    both = torch.cat([torch.from_numpy(a[::5, 8:11]), normal], 1)
    return both[:, [0, 2, 1, 3, 5, 4]].float() * torch.tensor([1, 1, -1, 1, 1, -1])


def phantom(a: np.ndarray) -> Tensor:
    check(a, 10, 10)
    if not np.allclose(a[:, 9], a[0, 6] - a[:, 6], atol=0.01):
        raise ValueError("Down and altitude disagree")
    dt = a[2:, 0] - a[:-2, 0]
    vel = (a[2:, 7:10] - a[:-2, 7:10]) / dt[:, None]
    v = vel[:, [1, 2, 0]] * [1, -1, -1]
    yaw, pitch, roll = np.deg2rad(a[2:, 3:6]).T
    cy, cp, cr = np.cos([yaw, pitch, roll])
    sy, sp, sr = np.sin([yaw, pitch, roll])
    # Negated body down axis of the ZYX attitude, mapped NED to east/up/south.
    up = np.column_stack([cy * sr - sy * sp * cr, cp * cr, cy * sp * cr + sy * sr])
    # A held value is never an additional training example or forecast.
    return torch.tensor(np.column_stack([v, up]), dtype=torch.float32).repeat_interleave(2, 0)[:-1]


def sources(root: Path, other: list[Bank]) -> tuple[Bank, Bank, Bank, dict]:
    pools: dict[str, dict[str, tuple[Tensor, Tensor]]] = {
        role: {} for role in ("extra", "melon", "phantom")
    }
    known: set[str] = set()
    traces = set().union(*(motion_keys(b) for b in other))
    counts = {}
    for src, (_, _, expected) in RELEASES.items():
        p = root / src / "manifest.json"
        if digest(p) != expected:
            raise ValueError("Missing or unexpected manifest")
        for k, rec in json.loads(p.read_bytes())["records"].items():
            raw = (p.parent / (k + ".csv")).read_bytes()
            if sha256(raw).hexdigest() != rec["sha256"] or rec["sha256"] in known:
                raise ValueError("Duplicate or changed CSV")
            if raw.splitlines()[0].decode() != HEADERS[src]:
                raise ValueError("Unknown schema")
            known.add(rec["sha256"])
            a = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)
            if len(a) != rec["n"]:
                raise ValueError("Changed sample count")
            x = phantom(a) if src == DJI else nano(a)
            role = (
                "phantom"
                if src == DJI
                else "melon" if rec["file"].startswith("data/test/") else "extra"
            )
            starts = torch.arange(0, len(x) - 40, 1 if role == "extra" else 20)
            windows = x[starts[:, None] + torch.arange(41)]
            pools[role][k] = (windows, x.new_empty(len(windows), 0))
            keys = motion_keys(Bank(windows, x.new_empty(0), [k] * len(windows)))
            if not keys or traces.intersection(keys):
                raise ValueError("Duplicated or empty motion")
            traces.update(keys)
            counts[k] = dict(role=role, n=len(windows), distinct=len(keys), sha=rec["sha256"])
    if [len(v) for v in pools.values()] != [12, 3, 61]:
        raise ValueError("Incomplete release")
    return (
        pack(pools["extra"]),
        pack(pools["melon"]),
        pack(pools["phantom"]),
        dict(
            records=counts,
            overlap=0,
            method="All nonconstant two-second XYZ velocity traces at 1 mm/s precision",
            sources=RELEASES,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for name in RELEASES:
        fetch(args.directory, name)
