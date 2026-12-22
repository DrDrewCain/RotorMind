"""Measure derotated flow from the pinned EuRoC left-camera archives."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .diagnose_recorded import read
from .optic_flight import exposure, motion, rays
from .recorded_eval import EUROC, TRAIN
from .recorded_words import digest
from .scene_memory import manifest
from .stereo_flight import AXES, TO_SIM, calibration
from .turn_trial import save


def matches(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    if any(v.shape != (240, 376) or v.dtype != np.uint8 for v in (a, b)):
        raise ValueError("Expected half-size monochrome camera frames")
    corners = cv2.goodFeaturesToTrack(a, 192, 0.015, 8, blockSize=5)
    if corners is None:
        empty = np.empty((0, 2), np.float32)
        return empty, empty
    dst, good, _ = cv2.calcOpticalFlowPyrLK(
        a, b, corners, np.empty_like(corners), winSize=(21, 21), maxLevel=3
    )
    back, found, _ = cv2.calcOpticalFlowPyrLK(
        b, a, dst, np.empty_like(dst), winSize=(21, 21), maxLevel=3
    )
    selected = (
        (good[:, 0] == 1)
        & (found[:, 0] == 1)
        & (np.linalg.norm((back - corners)[:, 0], axis=1) <= 1.5)
    )
    inside = ((dst[:, 0] >= 0) & (dst[:, 0] < [376, 240])).all(1)
    keep = selected & inside
    return corners[keep, 0], dst[keep, 0]


def observed_velocity(samples: torch.Tensor, tick: int, start: int, end: int) -> np.ndarray:
    """Restrict geometry to the same 20 Hz samples used by the motion predictor."""
    if not (200 <= tick < len(samples) and tick - 200 <= start < end <= tick):
        raise ValueError("Invalid observation clock")
    indices = torch.arange(tick - 200, tick + 1, 10)
    valid = samples[indices[(indices >= start) & (indices <= end)]]
    if len(valid) < 2 or not valid.isfinite().all():
        raise ValueError("Insufficient measured velocities")
    return valid.mean(0).numpy()


def build(root: Path, name: str, *, transverse: bool = False) -> dict:
    import cv2

    if name not in EUROC:
        raise ValueError("Unknown sequence")
    folder = root / "external/vision-eth" / name
    meta = json.loads((folder / "meta.json").read_bytes())
    path = root / "euroc" / (name + ".csv")
    archive = folder / "pair.zip"
    if digest(path) != meta["reference"] or digest(archive) != meta["sha_pairs"]:
        raise ValueError("Unverified images or motion")
    k, d, body = calibration(folder / "cam0.yaml", meta["cameras"][0]["calib"])
    src = read(path.read_bytes())
    times = np.loadtxt(path, dtype=np.int64, delimiter=",", usecols=0, skiprows=1)
    if (times[1:] <= times[:-1]).any():
        raise ValueError("Bad motion timestamps")
    ticks = torch.arange(200, len(times) - 200, 50 if name in TRAIN else 200)
    frames = {}
    counts = []
    output = []
    with ZipFile(archive) as zf:
        for tick, stamp, issued, left, _ in meta["frames"]:
            i = exposure(times, tick, issued, stamp)
            raw = zf.read(f"{tick}-0.png")
            if sha256(raw).hexdigest() != left[1] or tick in frames:
                raise ValueError("Duplicate or mismatched frame")
            orientation = TO_SIM @ src.attitude[i].numpy() @ body[:3, :3]
            frames[tick] = (stamp, i, orientation, raw)
        for tick in ticks.tolist():
            features = np.zeros((7, 16), np.float32)
            n = 0
            if tick in frames and tick - 50 in frames:
                t0, i0, r0, a = frames[tick - 50]
                t1, i1, r1, b = frames[tick]
                dt = (t1 - t0) * 1e-9
                if not (0 <= i0 < i1 <= tick and 0.15 <= dt <= 0.35):
                    raise ValueError("Camera interval mismatch")
                features[:, :3] = AXES @ r1
                features[:, 3:6] = AXES @ ((r1 - r0) / dt)
                p, q = matches(
                    *[
                        cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                        for raw in (a, b)
                    ]
                )
                n = len(p)
                if n >= 5:

                    def undistort(points: np.ndarray) -> np.ndarray:
                        return np.asarray(cv2.undistortPoints(points[:, None], k, d)[:, 0])

                    velocity = observed_velocity(src.velocity, tick, i0, i1)
                    features[:, 6:] = motion(
                        rays(undistort(p), r0),
                        rays(undistort(q), r1),
                        dt,
                        velocity,
                        transverse=transverse,
                    )
            counts.append(n)
            output.append(features)
    return dict(
        ticks=ticks,
        features=torch.from_numpy(np.stack(output)),
        counts=counts,
        source=digest(folder / "meta.json"),
        reference=meta["reference"],
    )


def prepare(root: Path, out: Path, *, transverse: bool = False) -> None:
    import cv2

    cv2.setNumThreads(1)
    out.mkdir(exist_ok=False)
    meta = manifest(root)
    records = {}
    for name in EUROC:
        data = build(root, name, transverse=transverse)
        file = out / (name + ".pt")
        torch.save(data, file)
        counts = data["counts"]
        records[name] = dict(
            windows=len(counts),
            supported=sum(n >= 5 for n in counts),
            median=float(np.median(counts)),
            source=data["source"],
            reference=data["reference"],
            sha=digest(file),
        )
        print(
            name,
            records[name]["windows"],
            records[name]["supported"],
            records[name]["median"],
            flush=True,
        )
    save(out, "catalog", dict(**meta, records=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--transverse", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    prepare(args.root, args.out, transverse=args.transverse)
