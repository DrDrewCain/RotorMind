"""Replay the two original benchmarks and a separate set of UnCal flights."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import torch
from torch import Tensor
from . import feedback_trial as fb
from .flight_recall import report
from .inertial_replay import audit as audit_eth
from .online_motion_trial import record
from .periodic_flight import project
from .phase_flight import align
from .recorded_eval import rotation_matrix, TEST
from .recorded_words import digest
from .sequence_flight import Window
from .sequence_trial import metrics, predict
from .swarm_field import check_training, moving, restore
from .tilt_flight import regular, prepare
from .tilt_trial import euroc
from .turn_trial import make, save
from .world_adapter import fingerprint

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/periodic-policy.json"
STEP = 50_000_000


def sample(t: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, Tensor, Window | None]:
    if (
        len(t) < 2
        or np.diff(t).min() <= 0
        or np.diff(t).max() > STEP
        or values.shape != (len(t), 7)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid mocap series")
    grid = np.arange(t[0], t[-1] + 1, STEP)
    ids = t.searchsorted(grid, side="right") - 1
    if (t[ids] > grid).any() or (grid - t[ids] >= STEP).any():
        raise ValueError("Noncausal measurement")
    xyz = values[ids][:, [0, 2, 1]] * [1, 1, -1]
    v = torch.tensor((xyz[2:] - xyz[:-2]) * 10, dtype=torch.float32)
    if len(grid) < 43:
        return xyz, v, None
    q = torch.as_tensor(values[ids[2:], 3:], dtype=torch.float32)
    # The calibrated marker-frame body-up vector in the public T_body_gt.
    axis = q.new_tensor([0.035371796248467695, -0.04400253283071083, -0.998405034610022])
    normal = (rotation_matrix(q) @ axis)[:, [0, 2, 1]] * axis.new_tensor([1, 1, -1])
    ticks = torch.arange(20, len(v) - 20, 20)
    i = ticks[:, None] + torch.arange(-20, 1)
    h = torch.cat([normal[i], v[i]], 1)
    y = v[ticks[:, None] + torch.arange(5, 21, 5)]
    if not torch.equal(y[:-1, -1], h[1:, -1]):
        raise ValueError("Mismatched one-second forecast")
    return xyz, v, (h, torch.ones_like(h[:, :, 0], dtype=torch.bool), y)


def load_files(root: Path, policy: dict) -> tuple[dict, dict]:
    folder = root / "external/multi-uav"
    if digest(folder / "body-gt.yaml") != policy["calibration"]:
        raise ValueError("Wrong marker calibration")
    pins = json.loads(POLICY.with_name("uncal-files.json").read_bytes())
    seen: set[bytes] = set()
    hashes = set()
    recordings = {}
    manifest = {}
    for i, (key, size, name) in enumerate(policy["files"]):
        group = ("vertical", "dark", "forward", "three_d")[i]
        label = "verticalFig8" if i == 0 else group
        path = folder / ("muse-poses.json" if i == 0 else f"muse-{key}.json")
        data = json.loads(path.read_bytes())
        if (
            digest(path) != pins[str(key)]["extracted_sha256"]
            or data["sha"] != pins[str(key)]["sha256"]
            or data["url"] != pins[str(key)]["source"]
            or data["size"] != size
            or data["sha"] in hashes
            or not data["chunks"]
        ):
            raise ValueError("Unexpected or duplicate bag")
        hashes.add(data["sha"])
        t = np.array([r[0] for r in data["rows"]], dtype=np.int64)
        vals = np.array([r[1:] for r in data["rows"]])
        if len(set(t)) != len(t):
            raise ValueError("Repeated timestamp")
        segments = {}
        for j, part in enumerate(
            np.split(np.arange(len(t)), np.flatnonzero((np.diff(t) <= 0) | (np.diff(t) > STEP)) + 1)
        ):
            if len(part) < 2:
                continue
            xyz, v, w = sample(t[part], vals[part])
            if len(xyz) >= 100:
                checks = moving(xyz[::2]) | moving(xyz[1::2])
                if checks & seen:
                    raise ValueError("Repeated moving trace")
                seen.update(checks)
            if w is not None:
                segments[f"{label}/{j}"] = (v, w)
        if not segments:
            raise ValueError("No usable segments")
        recordings[group] = segments
        manifest[group] = dict(
            file=name,
            source=data["url"],
            digest=digest(path),
            bag=data["sha"],
            poses=len(t),
            segments=len(segments),
            chunks=data["chunks"],
        )
    if not seen:
        raise ValueError("Missing leakage checks")
    check_training(root, seen)
    return recordings, dict(files=manifest, moving=len(seen))


def trace(out: Path, name: str, rows: list[dict]) -> dict:
    path = out / (name + ".jsonl")
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    score = metrics(rows)
    m = score["adaptive"]
    report(dataset=name, n=len(rows), accuracy=m["accuracy"], changed=m["changed"])
    return dict(**score, trace=digest(path))


def run(root: Path, out: Path, phase: bool = False) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = json.loads(POLICY.read_bytes())
    records, manifest = load_files(root, policy)
    audit_eth(root / "euroc", root / "external/eth-imu")
    info = json.loads((root / "turn-02/selection.json").read_bytes())
    axis = torch.tensor(info["axis"])
    records["euroc"] = {
        k: (t.velocity[::10], regular(t.velocity, t.attitude, axis, 200))
        for k, t in euroc(root, TEST).items()
    }
    base = restore(root)["natural"]
    net = make("turn").eval().requires_grad_(False)
    spec = info["selected"]["turn"]
    weights = root / "turn-02/turn.pt"
    if digest(weights) != spec["sha"] or fingerprint(base) != info["base"]:
        raise ValueError("Changed base or turn checkpoint")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    fb_meta = json.loads((root / "feedback-01/selection.json").read_bytes())
    heads = fb.restore_arms(root / "feedback-01", fb_meta)
    scores = {}
    combined: dict[str, list[dict]] = defaultdict(list)
    for group, segments in records.items():
        refs = {}
        arm_rows: dict[str, list[dict]] = defaultdict(list)
        seqs = {}
        for name, (v, w) in segments.items():
            b = prepare([w], base)

            def compare() -> dict[str, list[dict]]:
                r = predict(name, b, net, 1)
                control = record(b.history.numpy(), r, 20)
                result = dict(turn=r, online=control, periodic=project(b.history.numpy(), control))
                if phase:
                    result["phase"] = align(b.history.numpy(), control)
                return result

            replay = compare()
            if replay != compare():
                raise ValueError("Divergent online predictions")
            refs[name] = replay["turn"]
            seqs[name] = fb.regular(torch.cat([v, v], 1), base)
            for arm, rows in replay.items():
                arm_rows[arm].extend(rows)
                if group not in ("vertical", "euroc"):
                    combined[arm].extend(rows)
        if group in ("vertical", "euroc"):
            old = root / ("muse-01/20.jsonl" if group == "vertical" else "turn-02/euroc-turn.jsonl")
            ref = list(map(json.loads, old.read_bytes().splitlines()))
            result = arm_rows["online" if group == "vertical" else "turn"]
            if result != ref:
                raise ValueError("Original predictions changed")
        scores[group] = {k: trace(out, group + "-" + k, rows) for k, rows in arm_rows.items()}
        scores[group].update(fb.score_group(group, seqs, refs, heads, out, check_control=False)[0])
    scores["fresh"] = {k: trace(out, "fresh-" + k, v) for k, v in combined.items()}
    if (
        fingerprint(net) != spec["hash"]
        or fingerprint(base) != info["base"]
        or any(fingerprint(h) != fb_meta["selected"][k]["hash"] for k, h in heads.items())
    ):
        raise ValueError("Stored model changed")
    previous = None
    if phase:
        parent = root / "periodic-01/results.json"
        prev = json.loads(parent.read_bytes())
        for key, previous_arms in prev["scores"].items():
            if any(scores[key][k] != v for k, v in previous_arms.items()):
                raise ValueError("Reproduced scores differ")
        previous = digest(parent)
    gates = {}
    for group, arms in scores.items():
        p = arms["phase" if phase else "periodic"]
        gates[group] = bool(
            p["metrics_passed"]
            and p["adaptive"]["correct"]
            >= max(
                arms["online"]["adaptive"]["correct"],
                arms["turn"]["adaptive"]["correct"],
                p["control"]["correct"],
                249 if group == "euroc" else 0,
            )
        )
    save(
        out,
        "results",
        dict(
            policy=digest(POLICY),
            **(
                dict(phase_policy=digest(POLICY.with_name("phase-policy.json")), parent=previous)
                if phase
                else {}
            ),
            scores=scores,
            gates=gates,
            passed=all(gates.values()) and scores["fresh"]["periodic"]["enough_support"],
            manifest=manifest,
            base=info["base"],
            turn=spec["hash"],
            feedback=fb_meta["selected"],
            replay_identical=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", action="store_true")
    args = parser.parse_args()
    run(args.root, args.out, args.phase)
