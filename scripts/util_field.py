"""Read the pinned LearnSysLab UTIL v1 flight CSVs without extracting archive paths."""

from __future__ import annotations
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import torch
from torch import Tensor

from .dynamics_trial import Bank, pack
from .recorded_eval import rotation_matrix
from .recorded_words import digest

URL = "https://github.com/learnsyslab/util-uwb-dataset/releases/download/dataset-v1.0/dataset.7z"
ARCHIVE = "614aae9dd13f0881496b180488ee08fe7fc2bb488a91973ff80e29e91b591865"
BASE = "dataset/flight-dataset/csv-data"
NAME = r"const[1-4]-trial[1-7]-tdoa[23](?:-(?:traj|manual)[1-4])?"
FIELDS = b"t_pose,pose_x,pose_y,pose_z,pose_qx,pose_qy,pose_qz,pose_qw"


def parse(raw: bytes) -> np.ndarray:
    stream = io.BytesIO(raw)
    header = stream.readline().rstrip()
    if header.count(b",") != 26 or not header.endswith(b"," + FIELDS):
        raise ValueError("Missing pose fields")
    lines = []
    for line in stream:
        row = line.rstrip().split(b",", 19)
        if len(row) != 20:
            raise ValueError("Truncated CSV")
        if row[-1] != b",,,,,,,":
            lines.append(row[-1])
    pose = np.loadtxt(lines, delimiter=",", ndmin=2)
    if not len(pose) or pose.shape[1] != 8 or not np.isfinite(pose).all():
        raise ValueError("Invalid pose data")
    return pose


def convert(archive: Path, out: Path) -> None:
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected release")
    listing = subprocess.run(
        ["bsdtar", "-tvf", str(archive.resolve())], capture_output=True, text=True, check=True
    )
    files = {}
    for line in listing.stdout.splitlines():
        parts = line.split()
        path = parts[-1]
        if not path.startswith(BASE + "/") or not line.startswith("-"):
            continue
        stem = Path(path).stem
        if not re.fullmatch(NAME, stem) or path != f"{BASE}/{stem[:6]}/{stem}.csv" or stem in files:
            raise ValueError("Unexpected member")
        files[stem] = int(parts[4])
    if len(files) != 79 or not all(0 < s < 200_000_000 for s in files.values()):
        raise ValueError("Incomplete flight release")
    out.mkdir(exist_ok=False)
    records = {}
    with subprocess.Popen(
        ["bsdtar", "-xOf", str(archive.resolve()), BASE], stdout=subprocess.PIPE
    ) as process:
        assert process.stdout is not None
        try:
            for key, size in files.items():
                raw = process.stdout.read(size)
                if len(raw) != size or not raw.endswith(b"\n"):
                    raise ValueError("Incomplete member")
                p = parse(raw)
                np.savez_compressed(out / (key + ".npz"), pose=p)
                records[key] = dict(
                    csv=sha256(raw).hexdigest(),
                    pose=sha256(p.tobytes()).hexdigest(),
                    xyz=sha256(p[:, 1:4].tobytes()).hexdigest(),
                    n=len(p),
                )
                print(
                    key, len(p), float(np.max(np.abs(np.linalg.norm(p[:, 4:], axis=1) - 1))), flush=True
                )
            if process.stdout.read(1) or process.wait():
                raise ValueError("Unaccounted archive content")
        finally:
            if process.poll() is None:
                process.terminate()
    if any(len({r[k] for r in records.values()}) != 79 for k in ("csv", "pose", "xyz")):
        raise ValueError("Duplicate trajectory")
    meta = dict(release=URL, archive=ARCHIVE, records=records)
    (out / "catalog.json").write_text(json.dumps(meta, indent=2))


def segments(pose: np.ndarray) -> tuple[list[Tensor], dict]:
    if pose.ndim != 2 or pose.shape[1] != 8 or not len(pose) or not np.isfinite(pose).all():
        raise ValueError("Expected complete time, XYZ and orientation")
    stamps = np.rint(pose[:, 0] * 1e6).astype(np.int64)
    keep = np.r_[True, stamps[1:] > np.maximum.accumulate(stamps[:-1])]
    stamps = stamps[keep]
    kept = pose[keep]
    split = np.flatnonzero(np.diff(stamps) > 100000) + 1
    chunks = []
    omitted = 0
    for idx in np.split(np.arange(len(stamps)), split):
        t = stamps[idx]
        ticks = np.arange(t[0], t[-1] + 1, 50000)
        if len(ticks) < 44:
            omitted += 1
            continue
        j = idx[np.searchsorted(t, ticks, side="right") - 1]
        dt = stamps[j[3:]] - stamps[j[:-3]]
        if (stamps[j] > ticks).any() or (dt <= 0).any():
            raise ValueError("Noncausal pose support")
        velocity = (kept[j[3:], 1:4] - kept[j[:-3], 1:4]) / (dt[:, None] * 1e-6)
        q = torch.from_numpy(kept[j[3:]][:, [7, 4, 5, 6]])
        up = rotation_matrix(q)[:, :, 2]
        frame = torch.cat([torch.from_numpy(velocity), up], 1)
        frame = frame[:, [0, 2, 1, 3, 5, 4]] * frame.new_tensor([1, 1, -1, 1, 1, -1])
        chunks.append(frame.float())
    return chunks, dict(dropped=int((~keep).sum()), gaps=len(split), short=omitted)


CATALOG = "691557b12c8d85a2cd6dada664eb5474e26511eb5fbc337d44681063c7f21748"


def motion_keys(b: Bank) -> set[bytes]:
    traces = (b.series[:, :, :3] * 1000).round().int()
    moving = (traces.amax(1) != traces.amin(1)).any(1)
    return {sha256(x.tobytes()).digest() for x in traces[moving].numpy()}


def cohort(folder: Path, others: list[Bank]) -> tuple[Bank, dict]:
    path = folder / "catalog.json"
    if digest(path) != CATALOG:
        raise ValueError("Changed UTIL manifest")
    meta = json.loads(path.read_bytes())
    if meta["archive"] != ARCHIVE or len(meta["records"]) != 79:
        raise ValueError("Unexpected release")
    parts = {}
    seen: set[bytes] = set()
    audit = {}
    for name, rec in meta["records"].items():
        with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
            pose = f["pose"]
        if sha256(pose.tobytes()).hexdigest() != rec["pose"] or len(pose) != rec["n"]:
            raise ValueError("Changed recording")
        chunks, counts = segments(pose)
        n = 0
        for i, x in enumerate(chunks):
            anchor = torch.arange(0, len(x) - 40, 20)
            windows = x[anchor[:, None] + torch.arange(41)]
            parts[f"{name}/{i}"] = (windows, x.new_zeros(len(anchor), 4, 25))
            n += len(anchor)
        if not n:
            raise ValueError("Flight missing from replay")
        audit[name] = dict(**counts, n=n, segments=len(chunks), poses=len(pose))
    b = pack(parts)
    for source in others:
        seen.update(motion_keys(source))
    independent = motion_keys(b)
    if seen & independent:
        raise ValueError("Training or historical velocity sequence found in independent cohort")
    return b, dict(
        catalog=CATALOG,
        archive=ARCHIVE,
        source=URL,
        files=audit,
        referenceUnique=len(seen),
        transferUnique=len(independent),
        overlap=0,
        method="All 41-sample nonconstant XYZ velocity windows at 1 mm/s resolution, excluding timestamps",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    convert(args.archive, args.out)
