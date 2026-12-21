"""Test the added camera parameters on a development split before enabling them."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .world_batches import Batch, Inputs
from .world_adapter import Camera, Spatial, WorldAdapter, feedback, fingerprint


@torch.no_grad()
def recalls(camera: Camera, batch: Batch) -> dict[str, float]:
    counts, _ = feedback({"camera": camera(batch["camera"])}, batch)
    return {k: a / b for k, (a, b) in counts.items()}


def earns(before: dict[str, float], after: dict[str, float]) -> bool:
    classes = {"recall_" + k for k in ("floor", "background", "crate", "dock", "wall")}
    return (
        classes.issubset(before)
        and classes.issubset(after)
        and after["camera"] >= before["camera"] + 0.005
        and all(after[k] >= before[k] - 0.01 for k in classes)
    )


def train(inputs: Inputs, path: Path) -> None:
    torch.manual_seed(834)
    camera = WorldAdapter(inputs).camera.requires_grad_(False)
    original = fingerprint(camera)
    rng = random.Random(71)
    noise = np.random.default_rng(71)
    validation = inputs.camera(inputs.images["validation"], noise)
    before = recalls(camera, validation)
    spatial = Spatial()
    camera.spatial = spatial
    optim = torch.optim.AdamW(spatial.parameters(), lr=0.002)
    best = before
    weights = torch.tensor([1.0, 1.0, 1.5, 1.0, 2.0])
    for step in range(1, 1601):
        batch = inputs.camera(rng.sample(inputs.images["train"], 5), noise, augment=True)
        logits = camera(batch["camera"])
        loss = F.cross_entropy(logits, batch["objects"], weight=weights)
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(spatial.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if step % 100 == 0:
            scores = recalls(camera, validation)
            print(step, scores, flush=True)
            if earns(before, scores) and scores["camera"] > best["camera"]:
                best = scores
                temp = path.with_suffix(".tmp")
                torch.save(
                    dict(spatial=spatial.state_dict(), original=original, before=before, after=scores, step=step),
                    temp,
                )
                temp.replace(path)
    print("Before", before, "Selected", best)


def load(camera: Camera, path: Path) -> Spatial:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["original"] != fingerprint(camera) or not earns(data["before"], data["after"]):
        raise ValueError("Unqualified spatial adapter")
    model = Spatial()
    model.load_state_dict(data["spatial"])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    torch.set_num_threads(2)
    train(Inputs(args.root, args.frames), args.output)
