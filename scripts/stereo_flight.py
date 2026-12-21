"""Causal stereo observations for the one-second EuRoC motion benchmark.

See ETH Zurich, doi:10.3929/ethz-b-000690084. Positions and attitudes are
offline reference states. Do not infer onboard estimator performance from this.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .axis_flight import AxisForecast, OFFSETS
from .diagnose_recorded import read, summary
from .flight_recall import report
from .train_flight import directions
from .world_adapter import fingerprint
from .recorded_eval import EUROC, TRAIN
from .recorded_words import digest

CHANNELS = 9
HZ = 200
AGE_NS = (30_000_000, 110_000_000)
# EuRoC world coordinates are Z-up, RotorMind uses X east, Y up and Z south.
TO_SIM = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
AXES = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def image_indices(
    times: np.ndarray, left: list[int], right: list[int], *, train: bool
) -> dict[int, int]:
    """Latest synchronous pair with delivery margin, never nearest in either direction."""
    for stamps in (times, left, right):
        if len(stamps) and (np.asarray(stamps).dtype != np.int64 or (np.diff(stamps) <= 0).any()):
            raise ValueError("Expected strictly increasing integer nanoseconds")
    common = np.intersect1d(left, right)
    ticks = np.arange(HZ, len(times) - HZ, 50 if train else HZ)
    requested = np.union1d(ticks, ticks - 50)
    slots = np.searchsorted(common, times[requested] - AGE_NS[0], side="right") - 1
    return {
        int(k): int(common[j])
        for k, j in zip(requested, slots, strict=True)
        if j >= 0 and times[k] - common[j] <= AGE_NS[1]
    }


def clearance(points: np.ndarray) -> np.ndarray:
    """Signed visibility, ranges and corridor occupancy. Zero support is unknown."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid stereo points")
    result = np.zeros((len(AXES), CHANNELS), dtype=np.float32)
    distance = np.linalg.norm(points, axis=1)
    for j, axis in enumerate(AXES):
        along = points @ axis
        mask = (distance > 0.15) & (along > 0.55 * distance if j else True)
        if not mask.any():
            continue
        visible = distance[mask]
        narrow = distance[mask] ** 2 - along[mask] ** 2 < 0.65**2
        result[j] = [
            mask.mean(), (visible < 1.5).mean(), (visible < 3).mean(), (visible < 6).mean(),
            *(1 / np.quantile(visible, [0.15, 0.50, 0.85])),
            narrow.mean(), (narrow & (visible < 2)).mean(),
        ]
    return result


def images_at(ticks: Tensor, frames: dict[int, Tensor]) -> Tensor:
    """Pair current and preceding visual context without dropping unavailable rows."""
    missing = torch.zeros(7, CHANNELS)
    return torch.stack([
        torch.cat([frames.get(t, missing), frames.get(t - 50, missing)], dim=1)
        for t in ticks.tolist()
    ])


@dataclass
class Scale:
    mean: Tensor
    std: Tensor

    @classmethod
    def from_training(cls, train: Tensor) -> Scale:
        if train.ndim != 3 or train.size(1) != 7 or not train.isfinite().all():
            raise ValueError("Invalid training features")
        std, mean = torch.std_mean(train, dim=(0, 1), correction=0)
        return cls(mean, std.clamp_min(1e-4))

    def apply(self, x: Tensor) -> Tensor:
        return ((x - self.mean) / self.std).clamp(-6, 6)


def calibration(path: Path, expected: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import yaml

    if digest(path) != expected:
        raise ValueError("Changed stereo calibration")
    c = yaml.safe_load(path.read_bytes())
    if (c["camera_model"], c["distortion_model"], c["resolution"]) != (
        "pinhole", "radial-tangential", [752, 480]
    ):
        raise ValueError("Unexpected camera calibration")
    fx, fy, cx, cy = c["intrinsics"]
    k = np.array([[fx/2, 0, (cx-0.5)/2], [0, fy/2, (cy-0.5)/2], [0, 0, 1]])
    return k, np.array(c["distortion_coefficients"]), np.array(c["T_BS"]["data"]).reshape(4, 4)


class Rig:
    """Half-resolution calibrated disparity, mapped back to body coordinates."""

    def __init__(self, folder: Path, specs: list[dict]) -> None:
        import cv2

        left, right = [
            calibration(folder / f"cam{i}.yaml", spec["calib"]) for i, spec in enumerate(specs)
        ]
        size = (376, 240)
        relative = np.linalg.inv(right[2]) @ left[2]
        a, b, p, q, self.depth, *_ = cv2.stereoRectify(
            *left[:2], *right[:2], size, relative[:3, :3], relative[:3, 3],
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        self.maps = [
            cv2.initUndistortRectifyMap(*c[:2], rot, mat, size, cv2.CV_16SC2)
            for c, rot, mat in [(left, a, p), (right, b, q)]
        ]
        self.body = left[2][:3, :3] @ a.T
        self.offset = left[2][:3, 3]
        self.matcher = cv2.StereoSGBM.create(
            minDisparity=0, numDisparities=64, blockSize=5, P1=200, P2=800,
            disp12MaxDiff=1, uniquenessRatio=9, speckleWindowSize=36, speckleRange=2,
        )

    def cloud(self, pair: list[np.ndarray], rotation: np.ndarray) -> np.ndarray:
        import cv2

        if len(pair) != 2 or any(x.shape != (240, 376) or x.dtype != np.uint8 for x in pair):
            raise ValueError("Expected two half-resolution monochrome frames")
        rectified = [
            cv2.remap(cv2.equalizeHist(x), *maps, cv2.INTER_LINEAR)
            for x, maps in zip(pair, self.maps, strict=True)
        ]
        disparity = self.matcher.compute(*rectified).astype(np.float32) / 16
        cloud = cv2.reprojectImageTo3D(disparity, self.depth)[::4, ::4]
        surface = cloud[(disparity[::4, ::4] >= 1.5) & (cloud[:, :, 2] > 0)]
        return np.asarray((surface @ self.body.T + self.offset) @ rotation.T @ TO_SIM.T)

    def measure(self, pair: list[np.ndarray], rotation: np.ndarray) -> tuple[Tensor, int]:
        world = self.cloud(pair, rotation)
        return torch.from_numpy(clearance(world)), len(world)


def extract(
    root: Path, name: str, *, observe: Callable[[int, int, np.ndarray], None] | None = None
) -> dict:
    """Audit timestamps and exact image contents before computing visual observations."""
    import cv2

    if name not in EUROC:
        raise ValueError("Unknown recording")
    folder = root / "external/vision-eth" / name
    ref = root / "euroc" / (name + ".csv")
    meta = json.loads((folder / "meta.json").read_bytes())
    if digest(ref) != meta["reference"] or digest(folder / "pair.zip") != meta["sha_pairs"]:
        raise ValueError("Wrong image or reference archive")
    stamps = np.loadtxt(ref, delimiter=",", skiprows=1, dtype=np.int64, usecols=0)
    pose = read(ref.read_bytes()).attitude.numpy()
    rig = Rig(folder, meta["cameras"])
    frames: dict[int, Tensor] = {}
    ages, support = [], []
    with ZipFile(folder / "pair.zip") as archive:
        for tick, stamp, issued, left, right in meta["frames"]:
            if (
                tick in frames or not 0 <= tick < len(stamps) or int(stamps[tick]) != issued
                or not AGE_NS[0] <= issued - stamp <= AGE_NS[1]
            ):
                raise ValueError("Stale, future or misaligned image")
            index = int(np.searchsorted(stamps, stamp, side="right")) - 1
            if index < 0 or index > tick:
                raise ValueError("Invalid exposure pose")
            pair = []
            for i, info in enumerate([left, right]):
                raw = archive.read(f"{tick}-{i}.png")
                if sha256(raw).hexdigest() != info[1]:
                    raise ValueError("Camera frame digest mismatch")
                pair.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED))
            cloud = rig.cloud(pair, pose[index])
            frames[tick] = torch.from_numpy(clearance(cloud))
            support.append(len(cloud))
            if observe is not None:
                observe(tick, index, cloud)
            ages.append(issued - stamp)
    ticks = torch.arange(HZ, len(stamps) - HZ, 50 if name in TRAIN else HZ)
    return dict(
        features=images_at(ticks, frames), ticks=ticks,
        audit=dict(
            name=name, source=digest(folder / "meta.json"), windows=len(ticks), pairs=len(frames),
            missing=sum(k not in frames for k in ticks.tolist()), unpaired=meta["unpaired"],
            age_ns=[min(ages), max(ages)] if ages else [],
            points=np.percentile(support, [0, 50, 100]).tolist() if support else [],
        ),
    )


def velocity_features(v: Tensor, ticks: Tensor) -> Tensor:
    """Project the last 12 seconds of measured motion along each signed axis."""
    if (
        v.shape != (len(v), 3) or not ticks.numel()
        or ticks.ndim != 1 or ticks.min() < HZ or ticks.max() >= len(v)
    ):
        raise ValueError("Incomplete trajectory history")
    axes = torch.as_tensor(AXES, dtype=v.dtype)
    velocity = v[ticks]
    peak = velocity.abs().amax(1, keepdim=True)
    sign = velocity @ axes.T
    length = len(ticks)
    mask = axes[:, 1].expand(length, -1)
    features = [
        sign, sign.abs(), peak.expand(-1, 7), sign - peak, mask, mask.abs(),
        F.one_hot(directions(velocity), 7).float(),
    ]
    for lag in (10, 30, 60, 110, HZ):
        prev = ticks - lag
        acc = (velocity - v[prev]) * (HZ / lag)
        projected = velocity + acc
        features.extend([
            acc @ axes.T, (acc @ axes.T).abs(), projected @ axes.T,
            projected.abs().amax(1, keepdim=True).expand(-1, 7),
        ])
    for horizon in (2, 5, 12):
        history = v[(ticks[:, None] - torch.arange(0, horizon * HZ, 20)).clamp_min(0)]
        signed = history @ axes.T
        features += [signed.mean(1), signed.std(1), signed.amax(1), signed.amin(1)]
        distance = signed.cumsum(1) / 10
        features += [distance.amax(1), distance.amin(1)]
    return torch.stack(features, 2).asinh()


def orientation_features(v: Tensor, attitude: Tensor, ticks: Tensor) -> Tensor:
    """Project orientation changes on the EuRoC clock."""
    if attitude.shape != (len(v), 3, 3):
        raise ValueError("Missing rotation measurements")
    axes = torch.as_tensor(AXES, dtype=v.dtype)
    pitch = torch.as_tensor(TO_SIM, dtype=v.dtype) @ attitude[ticks]
    pose = [pitch[:, :, j] @ axes.T for j in range(3)]
    for lag in (10, 30, 60, 110, HZ):
        prev = ticks - lag
        change = pitch @ attitude[prev].transpose(1, 2)
        tilt = change[:, :, 2] - v.new_tensor([0, 1, 0])
        pose += [tilt @ axes.T, (pitch[:, :, 2] - (attitude[prev, :, 2] @ v.new_tensor(TO_SIM).T)) @ axes.T]
    return torch.stack(pose, 2)


class Forecast(nn.Module):
    """Score each candidate relative to a shared four-step JEPA prior."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Dropout(0.2))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(96, 24), nn.SiLU(), nn.Linear(24, 1)) for _ in range(2)
        )

    def forward(self, x: Tensor, prior: Tensor, now: Tensor) -> Tensor:
        hidden = self.encoder(x)
        bank = torch.cat([hidden, hidden.amax(dim=1, keepdim=True).expand_as(hidden)], dim=2)
        result = prior.clone()
        for expert, mask in zip(self.experts, (now == 0, now != 0), strict=True):
            if mask.any():
                result[mask] += expert(bank[mask]).squeeze(-1)
        return result


PRIOR_HASH = "a142d1ce98500c70d9d40619a20fb0c98609a706fad6b8c6b6f8114743e960bc"
ARMS = ("motion", "pose", "stereo")
SEEDS = (409, 419, 431)


@dataclass
class Example:
    x: Tensor
    prior: Tensor
    now: Tensor
    y: Tensor


def join(rows: list[Example]) -> Example:
    return Example(
        torch.cat([a.x for a in rows]), torch.cat([a.prior for a in rows]),
        torch.cat([a.now for a in rows]), torch.cat([a.y for a in rows]),
    )


def prior_model(path: Path) -> AxisForecast:
    model = AxisForecast().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if fingerprint(model) != PRIOR_HASH:
        raise ValueError("Unexpected prior model")
    return model


@torch.no_grad()
def velocity_example(v: Tensor, ticks: Tensor, model: AxisForecast) -> Example:
    history = v[ticks[:, None] + torch.tensor(OFFSETS) * 10]
    logits = torch.cat([model(x, 4) for x in history.split(128)])
    x = torch.cat([velocity_features(v, ticks), logits.transpose(1, 2)], dim=2)
    return Example(x, logits[:, -1], directions(v[ticks]), directions(v[ticks + HZ]))


@torch.no_grad()
def sample(root: Path, name: str, model: AxisForecast, bank: Path, arm: str) -> Example:
    if name not in EUROC or arm not in ARMS:
        raise ValueError("Unexpected flight or condition")
    track = read((root / "euroc" / (name + ".csv")).read_bytes())
    v = track.velocity
    ticks = torch.arange(HZ, len(v) - HZ, 50 if name in TRAIN else HZ)
    base = velocity_example(v, ticks, model)
    orientation = orientation_features(v, track.attitude, ticks)
    if arm == "motion":
        orientation.zero_()
    visual = base.x.new_zeros(len(ticks), 7, 2 * CHANNELS)
    if arm == "stereo":
        path = bank / (name + ".pt")
        audit = json.loads((bank / (name + ".json")).read_bytes())
        if audit.pop("sha") != digest(path):
            raise ValueError("Changed stereo observations")
        data = torch.load(path, map_location="cpu", weights_only=True)
        manifest = root / "external/vision-eth" / name / "meta.json"
        if (
            audit != data["audit"] or audit["name"] != name or audit["source"] != digest(manifest)
            or json.loads(manifest.read_bytes())["reference"] != track.digest
            or not torch.equal(data["ticks"], ticks) or data["features"].shape != visual.shape
            or not data["features"].isfinite().all()
        ):
            raise ValueError("Misaligned visual and motion data")
        visual = data["features"]
    x = torch.cat([base.x, orientation, visual], dim=2)
    return Example(x, base.prior, base.now, base.y)


def fit(
    train: Example, dev: Example, scale: Scale, arm: str, seed: int, epochs: int = 32
) -> tuple[Forecast, int]:
    torch.manual_seed(seed)
    x, valid = scale.apply(train.x), scale.apply(dev.x)
    net = Forecast(x.size(2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    weights = x.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1])
    best, selected, params = -1.0, 0, {}
    report(epoch=0, train=len(x), validation=len(valid), seed=seed, arm=arm)
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            scores = net(x[ids], train.prior[ids], train.now[ids])
            F.cross_entropy(scores, train.y[ids], weight=weights).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        sched.step()
        with torch.no_grad():
            pred = net.eval()(valid, dev.prior, dev.now).argmax(1)
        m = summary(dev.y, dev.now, pred)
        changed = m["changed"]["correct"] / max(1, m["changed"]["n"])
        score = m["accuracy"] + 0.25 * (changed + m["macroRecall"])
        report(
            epoch=epoch, epochs=epochs, arm=arm, seed=seed, one_second=m["accuracy"],
            macro=m["macroRecall"], changes=changed, climb=[m["climbsCorrect"], m["climbs"]],
        )
        if score > best:
            best, selected, params = score, epoch, deepcopy(net.state_dict())
    if selected == 0:
        raise ValueError("Missing selected weights")
    net.load_state_dict(params)
    report(selected=selected, arm=arm, seed=seed)
    return net.eval().requires_grad_(False), selected
