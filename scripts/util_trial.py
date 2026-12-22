"""Locked transfer evaluation on separate physical flights from LearnSysLab UTIL."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .diagnose_recorded import summary
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .transition_time import Timing
from .transition_trial import ARMS, POLICY, compare, splits
from .turn_trial import save
from .util_field import cohort
from .world_adapter import fingerprint

LOCK = "d2df6d8aadf62c8d4f482f7b574ca9d015404584dc0f243e76d7ba13f640a1d2"


def load_locked(folder: Path) -> tuple[dict[str, Timing], dict]:
    path = folder / "checkpoints.json"
    if digest(path) != LOCK:
        raise ValueError("Unregistered checkpoints")
    locks = json.loads(path.read_bytes())
    result = json.loads((folder / "results.json").read_bytes())
    if (
        locks != result["checkpoints"]
        or result["policy"] != digest(POLICY)
        or result["encoder"] != LATENT
    ):
        raise ValueError("Changed training protocol")
    models = {}
    for arm in ARMS:
        weight = folder / (arm + ".pt")
        if digest(weight) != locks[arm]["sha"]:
            raise ValueError("Changed checkpoint file")
        net = Timing().eval().requires_grad_(False)
        net.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
        if fingerprint(net) != locks[arm]["hash"]:
            raise ValueError("Changed model fingerprint")
        models[arm] = net
    return models, locks


def intervals(rows: list[dict]) -> dict:
    """Draw complete recordings. A gap does not create a new independent flight."""
    sums: dict[str, list[int]] = {}
    for row in rows:
        item = sums.setdefault(row["file"].split("/")[0], [0, 0, 0])
        item[0] += int(row["fixed"] == row["actual"])
        item[1] += int(row["adaptive"] == row["actual"])
        item[2] += 1
    if len(sums) < 2:
        raise ValueError("Too few recorded flights")
    counts = np.array(list(sums.values()))
    picks = np.random.default_rng(555).integers(len(sums), size=(5000, len(sums)))
    fixed, online, n = counts[picks].sum(axis=1).T
    return {
        k: np.quantile(h / n, [0.025, 0.975]).tolist()
        for k, h in (("fixed", fixed), ("adaptive", online))
    }


def subset(rows: list[dict]) -> dict:
    actual = torch.tensor([r["actual"] for r in rows])
    now = torch.tensor([r["now"] for r in rows])
    return {k: summary(actual, now, torch.tensor([r[k] for r in rows])) for k in ("fixed", "adaptive")}


def run(root: Path, training: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    models, locks = load_locked(training)
    encoder, known = load_inputs(root)
    other = [b for group in splits(root, known) for b in group]
    bank, audit = cohort(root / "external/util-field/poses", other)
    save(out, "audit", audit)
    result = compare("util", bank, encoder, models, locks, out)
    slices: dict[str, dict] = {"Manual": {}, "Other flights": {}}
    by_arm = {}
    for arm in ARMS:
        rows = [json.loads(l) for l in (out / f"util-{arm}.jsonl").read_text().splitlines()]
        by_arm[arm] = rows
        for group in slices:
            samples = [r for r in rows if ("manual" in r["file"]) == (group == "Manual")]
            slices[group][arm] = subset(samples)
    ci = intervals(by_arm["timing"])
    count = len(audit["files"])
    support = torch.bincount(torch.tensor([r["actual"] for r in by_arm["timing"]]), minlength=7)
    passed = (
        result["passed"]
        and count >= 30
        and len(bank.flights) >= 1000
        and bool((support > 0).all())
        and all(bounds[0] >= 0.90 for bounds in ci.values())
    )
    save(
        out,
        "results",
        dict(
            policy=digest(POLICY),
            encoder=LATENT,
            checkpoints=locks,
            lock=LOCK,
            audit=digest(out / "audit.json"),
            flights=count,
            results=dict(util=result),
            support=support.tolist(),
            subsets=slices,
            independent=True,
            intervals=ci,
            passed=passed,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.training, args.out)
