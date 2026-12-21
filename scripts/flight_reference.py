"""Retrospective cross-checks of EuRoC labels. Never import into a predictor."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .inertial_replay import audit
from .recorded_eval import EUROC, TEST, rotation_matrix
from .recorded_words import digest
from .train_flight import directions, ACTIONS
from .turn_trial import save

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/flight-reference.json"


def interp(t: np.ndarray, xyz: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(q, t, col) for col in xyz.T], 1)


def clock_shift(t: np.ndarray, reference: np.ndarray, s: np.ndarray, observed: np.ndarray) -> int:
    """Offset in ms added to tracker time. Use the same overlap at all trial offsets."""
    for timestamps, pos in ((t, reference), (s, observed)):
        if (
            timestamps.ndim != 1
            or pos.shape != (len(timestamps), 3)
            or not len(pos)
            or (np.diff(timestamps) <= 0).any()
            or not np.isfinite(pos).all()
            or not np.isfinite(timestamps).all()
        ):
            raise ValueError("Invalid tracking samples")
    use = (s >= t[0] + 0.5) & (s <= t[-1] - 0.5)
    q, y = s[use], observed[use]
    if len(q) < 30:
        raise ValueError("Insufficient clock overlap")

    def distance(ms: int) -> tuple[float, int]:
        delta = y - interp(t, reference, q + ms * 0.001)
        return float(np.median(np.linalg.norm(delta, axis=1))), abs(ms)

    return min(range(-500, 501, 5), key=distance)


def slope(t: np.ndarray, p: np.ndarray, q: float, leica: bool) -> np.ndarray | None:
    span, gap = (0.16, 0.1) if leica else (0.08, 0.03)
    start, end = t.searchsorted([q - span, q + span])
    dt = t[start:end] - q
    if len(dt) < 4 or dt[0] >= 0 or dt[-1] <= 0 or np.diff(dt).max() > gap:
        return None
    centered = dt - dt.mean()
    result: np.ndarray = (centered @ p[start:end]) / (centered @ centered)
    return result


def label(v: np.ndarray | None) -> int | None:
    if v is None:
        return None
    vec = torch.as_tensor(v[[0, 2, 1]] * [1, 1, -1], dtype=torch.float32)
    return int(directions(vec[None])[0])


def corroboration(rows: list[dict]) -> dict:
    good = [r for r in rows if r["stable"] and r["tracker"] == r["position"] == r["actual"]]
    errors = sum(r["actual"] != r["predicted"] for r in good)
    return dict(
        n=len(rows),
        correct=sum(r["actual"] == r["predicted"] for r in rows),
        missing=sum(r["tracker"] is None for r in rows),
        consistent=len(good),
        consistentErrors=errors,
        hypotheticalCorrect=len(rows) - errors,
    )


def measure(root: Path, name: str, predictions: list[dict]) -> tuple[list[dict], dict]:
    src = root / "external/reference28" / name
    a = np.loadtxt(root / "euroc" / (name + ".csv"), delimiter=",")
    raw = np.loadtxt(src.with_suffix(".csv"), delimiter=",")
    cfg = yaml.safe_load(src.with_suffix(".yaml").read_text())
    leica = name.startswith("MH")
    extrinsic = np.array(cfg["T_BS"]["data"]).reshape(4, 4)
    t = (a[:, 0] - a[0, 0]) * 1e-9
    s = (raw[:, 0] - a[0, 0]) * 1e-9
    arm = extrinsic[:3, 3]
    p = a[:, 1:4]
    y = raw[:, 1:4]
    if leica:
        offset = rotation_matrix(torch.tensor(a[:, 4:8])).numpy() @ arm
        p = p + offset
    else:
        marker = rotation_matrix(torch.tensor(raw[:, 4:8])).numpy()
        y = y - marker @ extrinsic[:3, :3].T @ arm
    dt = clock_shift(t, p, s, y)
    cut = t <= 30
    first = clock_shift(t[cut], p[cut], s, y)

    def reconstructed(ms: int) -> tuple[np.ndarray, np.ndarray]:
        q = s + ms * 0.001
        valid = (q >= 0) & (q <= t[-1])
        xyz = y[valid]
        if leica:
            xyz = xyz - interp(t, offset, q[valid])
        return q[valid], xyz

    clocks = {"tracker": reconstructed(dt), "prefix": reconstructed(first), "raw": reconstructed(0)}
    v = torch.tensor(a[:, [8, 10, 9]] * [1, 1, -1], dtype=torch.float32)
    labels = directions(v).numpy()
    rows = []
    for i, rec in zip(range(400, len(t), 200), predictions, strict=True):
        actual = int(labels[i])
        if rec["source"] != name or rec["t"] != i // 200 or rec["actual"] != ACTIONS[actual]:
            raise ValueError("Changed benchmark target")
        measurements = {k: label(slope(ct, pos, t[i], leica)) for k, (ct, pos) in clocks.items()}
        stable = None
        position = None
        if i + 10 < len(t):
            stable = bool((labels[i - 10 : i + 11] == actual).all())
            position = label((a[i + 10, 1:4] - a[i - 10, 1:4]) / (t[i + 10] - t[i - 10]))
        rows.append(
            dict(
                file=name,
                t=rec["t"],
                current=int(labels[i - 200]),
                actual=actual,
                predicted=ACTIONS.index(rec["predicted"]),
                stable=stable,
                position=position,
                **measurements,
            )
        )

    def discrepancy(ms: int) -> float:
        times, xyz = reconstructed(ms)
        return float(np.median(np.linalg.norm(xyz - interp(t, a[:, 1:4], times), axis=1)))

    return rows, dict(
        offsetMs=dt,
        prefixMs=first,
        medianMetres=discrepancy(dt),
        rawMedianMetres=discrepancy(0),
        trackerRows=len(raw),
        **corroboration(rows),
    )


def run(root: Path, output: Path) -> None:
    cfg = json.loads(POLICY.read_bytes())
    audit(root / "euroc", root / "external/eth-imu")
    track = root / "external/reference28"
    hashes = {
        name + ext: digest(track / (name + ext))
        for name in EUROC
        for ext in (".csv", ".yaml", ".ref")
    }
    with (root / "live-run-05/updates.jsonl").open("rb") as f:
        raw = b"".join(islice(f, 448))
    if (
        sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != cfg["raw"]
        or sha256(raw).hexdigest() != cfg["trial"]
    ):
        raise ValueError("Changed tracker or forecasts")
    forecasts = [json.loads(row) for row in raw.splitlines()]
    evidence = []
    offsets = {}
    for key in TEST:
        rows, offsets[key] = measure(root, key, [r for r in forecasts if r["source"] == key])
        evidence.extend(rows)
    total = corroboration(evidence)
    if total["n"] != 448 or total["correct"] != 249:
        raise ValueError("Replay mismatch")
    summaries = {}
    for name, group in dict(
        all=evidence,
        changes=[r for r in evidence if r["current"] != r["actual"]],
        climbs=[r for r in evidence if r["actual"] == 3],
    ).items():
        checks = {}
        for k in ("tracker", "raw", "prefix", "position"):
            eligible = [r for r in group if r[k] is not None]
            checks[k] = dict(n=len(eligible), agree=sum(r[k] == r["actual"] for r in eligible))
        summaries[name] = dict(**corroboration(group), agreement=checks)
    save(
        output,
        "reference",
        dict(
            policy=digest(POLICY), sources=hashes, flights=offsets, summary=summaries, rows=evidence
        ),
    )
    print(offsets, summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.output)
