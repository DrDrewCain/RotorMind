"""Independent one-second replay on public PI-TCN and NeuroBEM measurements.

Read the byte range pinned in configs/replay/arpl-policy.json from the ARPL
long-horizon-dynamics data.zip release as external/neurobem/tails.zip.
No zip extraction, motor labels, precomputed velocity, or simulated trajectories.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import normalize

from .flight_recall import report
from .recorded_eval import rotation_matrix
from .recorded_words import digest
from .sequence_flight import Window
from .sequence_trial import metrics, predict
from .swarm_field import check_training, moving, restore
from .tilt_flight import prepare
from .tilt_trial import passed, restore_models, POLICY
from .world_adapter import fingerprint

SPEC = POLICY.with_name("arpl-policy.json")
COLUMNS = {
    "pi_tcn": ("t", "p_x", "p_y", "p_z", "q_w", "q_x", "q_y", "q_z"),
    "neurobem": ("t", "pos x", "pos y", "pos z", "quat w", "quat x", "quat y", "quat z"),
}


def session_name(name: str) -> str:
    stem = Path(name).stem
    return stem.split("_seg_")[0] + "/" + stem


def unique_paths(paths: dict[str, str]) -> list[str]:
    selected: dict[str, str] = {}
    for f in sorted(paths, key=lambda x: (x.split("/")[2] not in ("train", "valid"), x)):
        first = selected.setdefault(paths[f], f)
        if first.split("/")[1] != f.split("/")[1]:
            raise ValueError("Duplicate content across corpora")
    return sorted(selected.values())


def read_pose(raw: bytes, corpus: str) -> np.ndarray:
    stream = io.BytesIO(raw)
    columns = stream.readline().decode("ascii").strip().split(",")
    wanted = COLUMNS[corpus]
    if any(columns.count(name) != 1 for name in wanted):
        raise ValueError("Unexpected pose schema")
    return np.loadtxt(stream, delimiter=",", usecols=[columns.index(k) for k in wanted], ndmin=2)


def regular_grid(t: np.ndarray, pos: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        t.ndim != 1
        or len(t) < 2
        or pos.shape != (len(t), 3)
        or q.shape != (len(t), 4)
        or not all(np.isfinite(z).all() for z in (t, pos, q))
    ):
        raise ValueError("Incomplete pose")
    dt = np.diff(t)
    if dt.min() <= 0 or dt.max() > 0.011 or np.max(np.abs(np.linalg.norm(q, axis=1) - 1)) > 0.02:
        raise ValueError("Irregular measurement time or non-unit pose")
    # Resolve sub-nanosecond CSV noise. No future interpolation.
    ns = np.rint((t - t[0]) * 1e9).astype(np.int64)
    grid = np.arange(0, ns[-1] + 1, 50_000_000, dtype=np.int64)
    ids = ns.searchsorted(grid, side="right") - 1
    if np.any(ns[ids] > grid) or np.any(grid - ns[ids] > 11_000_000):
        raise ValueError("Stale observation")
    return pos[ids][:, [0, 2, 1]] * [1, 1, -1], q[ids]


def sample_pose(t: np.ndarray, pos: np.ndarray, q: np.ndarray) -> Window | None:
    xyz, quat = regular_grid(t, pos, q)
    velocity = torch.tensor((xyz[2:] - xyz[:-2]) * 10, dtype=torch.float32)
    if len(velocity) < 41:
        return None
    rot = rotation_matrix(normalize(torch.tensor(quat[2:], dtype=torch.float32), dim=1))
    normal = rot[:, [0, 2, 1], 2] * velocity.new_tensor([1, 1, -1])
    origin = torch.arange(20, len(velocity) - 20, 20)
    h = origin[:, None] + torch.arange(-20, 1)
    future = origin[:, None] + torch.arange(5, 21, 5)
    history = torch.cat([normal[h], velocity[h]], 1)
    y = velocity[future]
    if not torch.equal(y[:-1, -1], history[1:, -1]):
        raise ValueError("Feedback before observation")
    return history, torch.ones_like(history[:, :, 0], dtype=torch.bool), y


def inventory(root: Path) -> tuple[dict[str, dict[str, Window]], dict]:
    archive = root / "external/neurobem/tails.zip"
    policy = json.loads(SPEC.read_bytes())
    if digest(archive) != policy["sha256"]:
        raise ValueError("Unknown archive")
    records: dict[str, dict[str, Window]] = {k: {} for k in COLUMNS}
    intervals: dict[str, list[tuple[float, float]]] = {}
    seen: set[bytes] = set()
    sources: dict[str, dict] = {}
    with ZipFile(archive) as z:
        names = [k for k in z.namelist() if k.endswith(".csv") and "/rosbags/" not in k]
        paths = {k: sha256(z.read(k)).hexdigest() for k in names}
        keep = unique_paths(paths)
        if len(names) != 356 or len(keep) != 315:
            raise ValueError("Unexpected archive inventory")
        for path in keep:
            group = path.split("/")[1]
            key = session_name(path)
            flight = key.split("/")[0]
            data = read_pose(z.read(path), group)
            t, pos, q = data[:, 0], data[:, 1:4], data[:, 4:]
            spans = intervals.setdefault(flight, [])
            if any(t[-1] > a and b > t[0] for a, b in spans):
                raise ValueError(f"Overlapping segments in {flight}")
            spans.append((float(t[0]), float(t[-1])))
            xyz, _ = regular_grid(t, pos, q)
            checks = moving(xyz[::2]) | moving(xyz[1::2])
            if seen & checks or key in records[group]:
                raise ValueError("Repeated moving trajectory")
            seen.update(checks)
            samples = sample_pose(t, pos, q)
            if samples is not None:
                records[group][key] = samples
            sources[path] = dict(
                session=flight,
                sha=paths[path],
                samples=len(t),
                forecasts=len(samples[0]) if samples is not None else 0,
            )
    check_training(root, seen)
    if len(intervals) != 163:
        raise ValueError("Session count changed")
    return records, dict(
        files=sources,
        aliases={k: h for k, h in paths.items() if k not in sources},
        moving_windows=len(seen),
        archive=policy["sha256"],
        policy=digest(SPEC),
    )


def run(root: Path, trained: Path, out: Path) -> None:
    meta = json.loads((trained / "selection.json").read_bytes())
    expected = json.loads(SPEC.read_bytes())["checkpoints"]
    nets = restore_models(trained, meta)
    prior = restore(root)["natural"]

    def verify() -> None:
        if fingerprint(prior) != meta["base"] or any(
            fingerprint(n) != expected[k] for k, n in nets.items()
        ):
            raise ValueError("Unregistered external trial weights")

    verify()
    records, sources = inventory(root)
    out.mkdir(exist_ok=False)
    source = out / "sources.json"
    source.write_text(json.dumps(sources, indent=2, allow_nan=False))
    scores: dict[str, dict] = {}
    for group, tracks in records.items():
        scores[group] = {}
        batches = {k: prepare([v], prior) for k, v in tracks.items()}
        for arm, net in nets.items():
            rows = []
            for name, batch in batches.items():
                trace = predict(name, batch, net, 1)
                if trace != predict(name, batch, net, 1):
                    raise ValueError("Nonrepeatable updates")
                rows.extend(trace)
            f = out / f"{group}-{arm}.jsonl"
            f.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            m = metrics(rows)
            scores[group][arm] = dict(
                **m,
                trace=digest(f),
                segments=len(tracks),
                sessions=len({k.split("/")[0] for k in tracks}),
            )
            a = m["adaptive"]
            report(
                dataset=group + " / " + arm,
                n=len(rows),
                accuracy=a["accuracy"],
                changed=a["changed"],
            )
    verify()
    result = dict(
        scores=scores,
        sources=digest(source),
        selection=digest(trained / "selection.json"),
        replay_identical=True,
        aliases=len(sources["aliases"]),
        moving_windows=sources["moving_windows"],
        passed=all(passed(s) and s["tilt"]["enough_support"] for s in scores.values()),
        deployed=False,
    )
    tmp = out / "results.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("trained", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.trained, args.out)
