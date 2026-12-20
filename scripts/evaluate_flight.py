"""Audit held-out simulator episodes. The forecast has no control authority."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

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


def measure(root: Path, model: Path) -> dict:
    torch.set_num_threads(2)
    metadata = json.loads((model / "training.json").read_text())
    weights = (model / "flight.bin").read_bytes()
    nets = nn.ModuleList([expert(), expert()])
    nets.load_state_dict(torch.load(model / "flight.pt", weights_only=True))
    if (
        metadata.get("frame") != "intent-v3"
        or sha256(weights).hexdigest() != metadata["sha256"]
        or metadata["actions"] != ACTIONS
        or b"".join(p.detach().numpy().astype("<f4").tobytes() for p in nets.parameters())
        != weights
    ):
        raise ValueError("Browser weights differ from selected model")
    known = {**metadata["train"], **metadata["validation"]}
    results = {
        "sha256": metadata["sha256"],
        "selected_epoch": metadata["selected"],
        "actions": ACTIONS,
        "train_runs": len(metadata["train"]),
        "validation_runs": len(metadata["validation"]),
    }
    all_runs: list[dict] = []
    batches = []
    for split in ("holdout", "weather"):
        batch, unseen, audits = load(root / split)
        if (
            len(unseen) != 18
            or len(batch[0]) != 18 * 6 * 1199
            or any(a["ticks"] != 72000 for a in audits)
        ):
            raise ValueError("Incomplete fleet test")
        if unseen.keys() & known.keys() or set(unseen.values()) & set(known.values()):
            raise ValueError("Test contamination")
        if len(unseen) != len(audits) or any(a["weather"] != (split == "weather") for a in audits):
            raise ValueError("Missing audit or wrong conditions")
        known.update(unseen)
        all_runs.extend(audits)
        batches.append(batch)
        results[split] = {
            "orders": assess_orders(root / split, metadata["orders"]),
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
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    options = parser.parse_args()
    result = measure(options.root, options.model)
    options.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group in ("holdout", "weather"):
        print(group, result[group]["controller"])
        for name in ("all", "moving", "changed", "turning", "hold"):
            print(name, result[group]["forecast"].get(name))
