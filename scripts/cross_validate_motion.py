"""Compare route-free models on every EuRoC flight using whole-flight test folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .recorded_eval import EUROC, flights
from .train_recorded_motion import FOLDS


def summarize(rows: dict) -> dict:
    scores = [v["forecast"] for v in rows.values()]
    result: dict = {}
    for group in ("all", "moving", "changed", "starting", "stopping", "turning", "hold"):
        values = [s[group] for s in scores if group in s]
        total = sum(v["count"] for v in values)
        if not total:
            raise ValueError("Missing slice " + group)
        result[group] = {"count": total}
        for method in ("learned", "constant_velocity"):
            result[group][method] = {
                field: sum(v["count"] * v[method][field] for v in values) / total
                for field in ("action", "within_metre", "mean_metres")
            }
    cm = sum((torch.tensor(s["confusion"]) for s in scores), torch.zeros(7, 7))
    result["confusion"] = cm.int().tolist()
    result["macro_f1"] = float((2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean())
    return result


def paired_intervals(before: dict, after: dict) -> dict:
    """Resample whole recordings together. Fixed folds, no independent-frame assumption."""
    pairs = []
    for name in sorted(after):
        base = before[name]["forecast"]["all"]
        current = after[name]["forecast"]["all"]
        if base["count"] != current["count"]:
            raise ValueError("Mismatched paired windows")
        n = current["count"]
        pairs.append(
            [
                n,
                n * current["learned"]["action"],
                n * base["learned"]["action"],
                n * current["constant_velocity"]["action"],
            ]
        )
    draws = np.random.default_rng(227).integers(len(pairs), size=(10000, len(pairs)))
    total, trained, original, constant = np.asarray(pairs)[draws].sum(axis=1).T
    return {
        k: np.quantile(values / total, [0.025, 0.975]).tolist()
        for k, values in (
            ("action", trained),
            ("change_from_sim", trained - original),
            ("change_from_constant", trained - constant),
        )
    }


def compare(data: Path, base: Path, models: list[Path], stride: int = 200) -> dict:
    baseline = flights(data, base, stride=stride)
    if baseline["trained"] != "motion-only-v1":
        raise ValueError("Expected a motion-only baseline")
    rows: dict = {}
    frames = set()
    for model, (train, valid, test) in zip(models, FOLDS, strict=True):
        meta = json.loads((model / "training.json").read_bytes())
        if (
            meta["frame"] not in ("motion-only-v1", "inertial-v1")
            or set(meta["train"]).intersection(EUROC) != set(train)
            or set(meta["validation"]) != set(valid)
        ):
            raise ValueError("Incorrect training fold")
        frames.add(meta["frame"])
        if len(frames) != 1:
            raise ValueError("Mixed feature definitions across folds")
        run = flights(data, model, test, stride=stride)
        for name, row in run["flights"].items():
            if name in rows or baseline["flights"][name]["sha256"] != row["sha256"]:
                raise ValueError("Repeated or different test flight")
            rows[name] = dict(**row, checkpoint=run["checkpoint"])
    if set(rows) != set(EUROC) or len({row["sha256"] for row in rows.values()}) != len(rows):
        raise ValueError("Incomplete flight set")
    delta = {
        name: row["forecast"]["all"]["learned"]["action"]
        - baseline["flights"][name]["forecast"]["all"]["learned"]["action"]
        for name, row in rows.items()
    }
    after = summarize(rows)
    failed = [k for k, v in after.items() if isinstance(v, dict) and v["learned"]["action"] < 0.90]
    return {
        "stride_samples": stride,
        "horizon_seconds": 1,
        "threshold": 0.90,
        "failed_action_slices": failed,
        "frame": frames.pop(),
        "whole_flight_intervals_95": paired_intervals(baseline["flights"], rows),
        "before": summarize(baseline["flights"]),
        "baseline": baseline["checkpoint"],
        "after": after,
        "flights": rows,
        "action_delta": delta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("models", type=Path, nargs=len(FOLDS))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stride", type=int, default=200, help="200 for 1 Hz, 1 for overlapping windows at 200 Hz"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = compare(args.data, args.base, args.models, args.stride)
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
