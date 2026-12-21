"""Evaluate a RotorMind snapshot on disjoint, unmodified photographic panoramas."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor

from .live_world import initialize
from .seam_transfer import photos
from .world_batches import Inputs


def check_sources(folder: Path, training: dict[str, str]) -> list[dict]:
    rows: list[dict] = json.loads((folder / "manifest.json").read_bytes())
    if len(rows) < 128 or len(rows) % 64:
        raise ValueError("Need at least two complete 64-photo banks")
    hashes: set[str] = set()
    files = {p.name for p in folder.glob("*.jpg")}
    locations: list[list[float]] = []
    for r in rows:
        name = r["name"] + ".jpg"
        if name not in files or name in training:
            raise ValueError("Missing, reused or training photograph")
        files.remove(name)
        if not r["date_taken"] or not r["authors"] or len(r["coords"]) != 2:
            raise ValueError("Missing source metadata")
        if not all(math.isfinite(c) for c in r["coords"]) or any(
            math.dist(r["coords"], loc) <= 0.02 for loc in locations
        ):
            raise ValueError("Invalid or repeated shooting location")
        locations.append(r["coords"])
        digest = sha256((folder / name).read_bytes()).hexdigest()
        if digest != r["sha256"] or digest in hashes:
            raise ValueError("Duplicate or changed photograph")
        hashes.add(digest)
    if files:
        raise ValueError("Photograph missing from manifest")
    return rows


def count_unique(logits: Tensor, order: Tensor) -> Tensor:
    if logits.shape != (384, 64) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite scores on six full banks")
    if order.shape != (64,) or not torch.equal(order.sort().values, torch.arange(64)):
        raise ValueError("Candidate order must be a permutation")
    correct = logits.gather(1, order.argsort().repeat(6)[:, None])
    return ((logits >= correct).sum(1) == 1).reshape(6, 64)


@torch.no_grad()
def audit(root: Path, initial: Path, seam: Path, folder: Path) -> dict:
    torch.set_num_threads(2)
    training = torch.load(seam, map_location="cpu", weights_only=True)
    if not training.get("photos"):
        raise ValueError("Missing training photo hashes")
    check_sources(folder, training["photos"])
    cubes, hashes = photos(folder)
    if set(hashes.values()) & set(training["photos"].values()):
        raise ValueError("Projected panorama in training")
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, initial, None)
    net = online.model.eval()
    if not src.seam:
        raise ValueError("No seam expert")
    gen = torch.Generator().manual_seed(9483)
    results: list[dict] = []
    for bank in cubes.split(64):
        src.maps["photo"] = bank
        if "photo" not in src.test_cities:
            src.test_cities.append("photo")
        x = src.panorama("photo", gen, 1.0, 0.0)
        order = torch.randperm(64, generator=gen)
        logits = net({"panorama": x[:, :, order]})["panorama"]
        correct = count_unique(logits, order)
        results.append(dict(correct=int(correct.sum()), n=384, faces=correct.sum(1).tolist()))
    return dict(
        source=source,
        domain="ground photography, unmodified",
        projected=hashes,
        threshold=0.9,
        banks=results,
        passed=all(b["correct"] / b["n"] >= 0.9 for b in results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "initial", "seam", "folder", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.initial, args.seam, args.folder)
    with args.out.open("x") as stream:
        json.dump(result, stream)
    print(result["banks"], result["passed"])
