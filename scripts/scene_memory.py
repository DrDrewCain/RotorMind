"""Store short-lived 3D surfaces measured in successive EuRoC stereo pairs."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

from .diagnose_recorded import read
from .recorded_eval import EUROC
from .recorded_words import digest
from .stereo_flight import AXES, HZ, extract
from .turn_trial import save

GRID = 0.20
LIFE = 10 * HZ
FEATURES = 12
IMAGES = "485a8faa75f1b20c277e38c36b116c3de8ceb0621e8348bfcdcbdb66001d0d80"


def checked_frames(frames: list) -> None:
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(frames, frames[1:])):
        raise ValueError("Repeated or out-of-order stereo exposure")


def cells(xyz: np.ndarray) -> np.ndarray:
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not np.isfinite(xyz).all()
        or (np.abs(xyz) > 5000).any()
    ):
        raise ValueError("Invalid stereo coordinates")
    # Encode three signed cell indices as a single 48-bit spatial key.
    x, y, z = (np.floor(xyz / GRID).astype(np.int64) + 32768).T
    return np.asarray(np.unique((x << 32) | (y << 16) | z))


def centers(keys: np.ndarray) -> np.ndarray:
    return np.asarray((((keys[:, None] >> np.array([32, 16, 0])) & 65535) - 32768 + 0.5) * GRID)


class VoxelMemory:
    def __init__(self) -> None:
        self.frames: deque[tuple[int, list[int]]] = deque()
        self.counts: Counter[int] = Counter()
        self.last = -1
        self.exposure = -1

    def advance(self, tick: int) -> None:
        if tick < self.last:
            raise ValueError("Map lookup predates last observation")
        while self.frames and self.frames[0][0] <= tick - LIFE:
            _, expired = self.frames.popleft()
            for key in expired:
                self.counts[key] -= 1
                if not self.counts[key]:
                    del self.counts[key]
        self.last = tick

    def observe(self, tick: int, world: np.ndarray) -> None:
        if tick <= self.exposure:
            raise ValueError("Duplicate frame")
        keys = cells(world).tolist()
        self.advance(tick)
        self.frames.append((tick, keys))
        self.counts.update(keys)
        self.exposure = tick

    def confirmed(self, tick: int) -> np.ndarray:
        self.advance(tick)
        keys = np.fromiter((k for k, n in self.counts.items() if n >= 2), dtype=np.int64)
        return centers(keys)


def describe(world: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Separate close obstacles, broad surfaces and narrow corridors along each signed axis."""
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Invalid observation pose")
    points = world - position
    r2 = np.square(points).sum(1)
    mask = (r2 > 0.15**2) & (r2 <= 6**2)
    along = points[mask] @ AXES[1:].T
    lateral = r2[mask, None] - along**2
    out = np.zeros((7, FEATURES), dtype=np.float32)
    for i, radius in enumerate((0.45, 1.2)):
        ok = (lateral < radius**2) & (along > 0.1)
        d = np.where(ok, along, np.inf)
        nearest = np.sort(d, axis=0)[:3]
        if len(nearest) >= 3:
            out[1:, i * 6] = 1 / (0.25 + nearest[2])
        for j, limit in enumerate((0.6, 1.0, 1.6, 2.5, 5.0)):
            out[1:, i * 6 + j + 1] = np.log1p((d < limit).sum(0)) / 4
    return out


def manifest(root: Path) -> dict:
    seen: set[str] = set()
    hashes = {}
    pairs = 0
    for name in sorted(EUROC):
        meta = root / "external/vision-eth" / name / "meta.json"
        frames = json.loads(meta.read_bytes())["frames"]
        checked_frames(frames)
        images = {side[1] for r in frames for side in r[3:]}
        if images & seen:
            raise ValueError("Overlapping stereo frames across recordings")
        seen.update(images)
        hashes[name] = [[r[:2], r[3][1], r[4][1]] for r in frames]
        pairs += len(frames)
    if sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != IMAGES:
        raise ValueError("Image selection or source changed")
    return dict(pairs=pairs, unique=len(seen), overlap=0, digest=IMAGES)


def build(root: Path, name: str) -> dict:
    if name not in EUROC:
        raise ValueError("Unexpected flight")
    track = read((root / "euroc" / (name + ".csv")).read_bytes())
    pos = track.position.double().numpy()
    frames: dict[int, np.ndarray] = {}

    def add(tick: int, index: int, relative: np.ndarray) -> None:
        visible = relative[np.linalg.norm(relative, axis=1) <= 9]
        frames[tick] = visible + pos[index]

    checked = extract(root, name, observe=add)
    audit = checked["audit"]
    ticks = checked["ticks"].tolist()
    # Recreate the evaluation camera schedule separately at each training offset.
    observations = {}
    for offset in sorted({t % HZ for t in ticks}):
        memory = VoxelMemory()
        for tick in (t for t in ticks if t % HZ == offset):
            for t in (tick - 50, tick):
                if t in frames:
                    memory.observe(t, frames[t])
            recent = [frames[t] for t in (tick - 50, tick) if t in frames]
            local = centers(cells(np.concatenate(recent))) if recent else np.empty((0, 3))
            observations[tick] = np.stack(
                [describe(group, pos[tick]) for group in (local, memory.confirmed(tick))]
            )
    features = torch.from_numpy(np.stack([observations[t] for t in ticks]))
    if not torch.isfinite(features).all() or len(ticks) != len(observations):
        raise ValueError("Missing map features")
    audit["covered"] = (features.abs().sum((2, 3)) > 0).sum(0).tolist()
    return dict(ticks=checked["ticks"], features=features, audit=audit)


def run(root: Path, out: Path) -> None:
    import cv2

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=False)
    meta = manifest(root)
    records = {}
    print(json.dumps(meta), flush=True)
    for name in EUROC:
        payload = build(root, name)
        path = out / (name + ".pt")
        torch.save(payload, path)
        records[name] = dict(**payload["audit"], sha=digest(path))
        print(json.dumps(records[name]), flush=True)
    save(out, "catalog", dict(**meta, records=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
