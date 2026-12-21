"""Audit held-out simulator episodes. The forecast has no control authority."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .flight_orders import assess_orders
from .train_flight import ACTIONS, evaluate, expert, load


def summarize(audits: list[dict]) -> dict:
    counts = {
        name: sum(row[name] for row in audits)
        for name in (
            "ticks",
            "unsafeTicks",
            "separationTicks",
            "emptyInFlightTicks",
            "orders",
            "completed",
            "onTarget",
            "withinDeadline",
            "wrongPickup",
            "wrongDelivery",
        )
    }
    counts["largestMissMetres"] = max(row["largestMissMetres"] for row in audits)
    counts["surveyOnly"] = sum(not row["orders"] for row in audits)
    for key in ("completed", "onTarget", "withinDeadline"):
        counts[key + "Rate"] = counts[key] / counts["orders"] if counts["orders"] else None
    return counts


GROUPS = ("all", "moving", "changed", "starting", "stopping", "turning")


def episode_intervals(episodes: list[dict], draws: int = 5000, seed: int = 227) -> dict:
    """Resample whole fleet episodes within each site and weather condition."""
    if not episodes or draws < 1:
        raise ValueError("Need episodes and a positive number of draws")
    strata: dict[tuple[str, bool], list[int]] = {}
    for i, row in enumerate(episodes):
        strata.setdefault((row["site"], row["weather"]), []).append(i)
    rng = np.random.default_rng(seed)
    sample = np.concatenate(
        [rng.choice(ids, size=(draws, len(ids))) for ids in strata.values()], axis=1
    )
    intervals = {}
    for group in GROUPS:
        # Each pair holds the correct count and denominator, including empty groups.
        counts = np.array([row["actions"].get(group, (0, 0)) for row in episodes])
        hits, total = counts[sample].sum(axis=1).T
        seen = total > 0
        if seen.any():
            intervals[group] = {
                "accuracy": float(counts[:, 0].sum() / counts[:, 1].sum()),
                "p025_p975": np.quantile(hits[seen] / total[seen], [0.025, 0.975]).tolist(),
                "valid_draws": int(seen.sum()),
            }
    return {
        "unit": "fleet episode",
        "strata": len(strata),
        "draws": draws,
        "seed": seed,
        "groups": intervals,
    }


def accuracy_gate(results: dict, minimum: float = 0.90) -> dict:
    """Require each forecast slice and order metric to pass in both conditions."""
    if not 0 < minimum <= 1:
        raise ValueError("Expected a threshold in (0, 1]")
    scores: dict[str, float | None] = {}
    for split in ("holdout", "weather"):
        forecast = results[split]["forecast"]
        for key in (*GROUPS, *ACTIONS):
            row = forecast.get(key)
            scores[f"{split}.{key}"] = row["learned"]["action"] if row and row["count"] else None
        scores[f"{split}.within_metre"] = forecast["all"]["learned"]["within_metre"]
        if results.get("frame") == "motion-only-v1":
            continue
        orders = results[split]["orders"]
        n = orders["coverage"]["multiple"]
        scores[f"{split}.dispatch_agreement"] = orders["agreementMultiple"]["learned"] / n if n else None
        calibrated = orders["calibrated"]
        for name, score in zip(orders["targets"], calibrated["within10pct"], strict=True):
            scores[f"{split}.{name}_within_10pct"] = score if calibrated["count"] else None
        scores[f"{split}.both_within_10pct"] = calibrated["both"] if calibrated["count"] else None
    failed = [key for key, value in scores.items() if value is None or not minimum <= value <= 1]
    return {"minimum": minimum, "scores": scores, "failed": failed, "passed": not failed}


def measure(root: Path, model: Path) -> dict:
    torch.set_num_threads(2)
    metadata = json.loads((model / "training.json").read_text())
    weights = (model / "flight.bin").read_bytes()
    nets = nn.ModuleList([expert(), expert()])
    nets.load_state_dict(torch.load(model / "flight.pt", weights_only=True))
    if (
        metadata.get("frame") not in ("intent-v3", "motion-only-v1")
        or sha256(weights).hexdigest() != metadata["sha256"]
        or metadata["actions"] != ACTIONS
        or b"".join(p.detach().numpy().astype("<f4").tobytes() for p in nets.parameters())
        != weights
    ):
        raise ValueError("Browser weights differ from selected model")
    known = {**metadata["train"], **metadata["validation"]}
    motion_only = metadata["frame"] == "motion-only-v1"
    results = {
        "frame": metadata["frame"],
        "sha256": metadata["sha256"],
        "selected_epoch": metadata["selected"],
        "actions": ACTIONS,
        "train_runs": len(metadata["train"]),
        "validation_runs": len(metadata["validation"]),
    }
    all_runs: list[dict] = []
    batches = []
    for split in ("holdout", "weather"):
        batch, unseen, audits = load(root / split, motion_only=motion_only)
        if (
            len(unseen) != 18
            or len(batch[0]) != 18 * 6 * 1199
            or any(a["ticks"] != 72000 or a["track_lengths"] != [1201] * 6 for a in audits)
        ):
            raise ValueError("Incomplete fleet test")
        if unseen.keys() & known.keys() or set(unseen.values()) & set(known.values()):
            raise ValueError("Test contamination")
        if len(unseen) != len(audits) or any(a["weather"] != (split == "weather") for a in audits):
            raise ValueError("Missing audit or wrong conditions")
        for i, audit in enumerate(audits):
            rows = slice(i * 6 * 1199, (i + 1) * 6 * 1199)
            prediction = evaluate(nets, tuple(t[rows] for t in batch))
            audit["actions"] = {
                name: [round(prediction[name]["learned"]["action"] * prediction[name]["count"]),
                       prediction[name]["count"]]
                for name in GROUPS if name in prediction
            }
        known.update(unseen)
        all_runs.extend(audits)
        batches.append(batch)
        results[split] = {
            "orders": None if motion_only else assess_orders(root / split, metadata["orders"]),
            "controller": summarize(audits),
            "forecast": evaluate(nets, batch),
            "episodes": audits,
            "tracks": unseen,
        }
    combined = tuple(torch.cat(group) for group in zip(*batches, strict=True))
    prediction = evaluate(nets, combined)
    matrix = torch.tensor(prediction["confusion"])
    prediction["macro_f1"] = float(
        (2 * matrix.diag() / (matrix.sum(1) + matrix.sum(0)).clamp_min(1)).mean()
    )
    results["combined"] = {"forecast": prediction, "controller": summarize(all_runs)}
    results["episode_bootstrap"] = episode_intervals(all_runs)
    results["gate"] = accuracy_gate(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-pass", action="store_true", help="Exit 1 if any evaluated slice misses 90%")
    options = parser.parse_args()
    result = measure(options.root, options.model)
    options.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group in ("holdout", "weather"):
        print(group, result[group]["controller"])
        for name in (*GROUPS, "hold"):
            print(name, result[group]["forecast"].get(name))
    for metric in result["gate"]["failed"]:
        value = result["gate"]["scores"][metric]
        print("FAIL", metric, f"{value:.2%}" if value is not None else "missing")
    if options.require_pass and not result["gate"]["passed"]:
        raise SystemExit(1)
