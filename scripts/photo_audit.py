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


def check_sources(
    folder: Path, training: dict[str, str], *, previous: list[dict] | None = None
) -> list[dict]:
    rows: list[dict] = json.loads((folder / "manifest.json").read_bytes())
    if previous is not None and (len(previous) < 128 or len(previous) % 64):
        raise ValueError("Missing original photo banks")
    prior = previous or []
    if not rows or len(prior) + len(rows) < 128 or len(rows) % 64:
        raise ValueError("Need at least two complete 64-photo banks")
    hashes = {row["sha256"] for row in prior}
    names = {row["name"] for row in prior}
    files = {p.name for p in folder.glob("*.jpg")}
    locations: list[list[float]] = [row["coords"] for row in prior]
    for r in rows:
        name = r["name"] + ".jpg"
        if name not in files or name in training or r["name"] in names:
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


def verified_training(folder: Path, expected: dict[str, str]) -> Tensor:
    banks, hashes = photos(folder)
    if not expected or hashes != expected:
        raise ValueError("Expected the original panorama training bank only")
    return banks


@torch.no_grad()
def audit(
    root: Path,
    initial: Path,
    seam: Path,
    folder: Path,
    additional: Path | None = None,
    replay_training: Path | None = None,
) -> dict:
    torch.set_num_threads(2)
    training = torch.load(seam, map_location="cpu", weights_only=True)
    if not training.get("photos"):
        raise ValueError("Missing training photo hashes")
    primary = check_sources(folder, training["photos"])
    cubes, hashes = photos(folder)
    if additional is not None:
        check_sources(additional, training["photos"], previous=primary)
        fresh, fresh_hashes = photos(additional)
        if set(hashes.values()) & set(fresh_hashes.values()):
            raise ValueError("Reused projected panorama")
        hashes.update(fresh_hashes)
        cubes = torch.cat((cubes, fresh))
    if set(hashes.values()) & set(training["photos"].values()):
        raise ValueError("Projected panorama in training")
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, initial, None)
    net = online.model.eval()
    if not src.seam:
        raise ValueError("No seam expert")
    gen = torch.Generator().manual_seed(9483)
    updates = []
    if replay_training is not None:
        # Never reuse the probes for feedback. Check the exact projected
        # fingerprints before updating even once. Discard this copy after scoring.
        train = verified_training(replay_training, training["photos"])
        src.train_cities.append("photo_training")
        for bank in train.split(64):
            src.maps["photo_training"] = bank
            features = src.panorama("photo_training", torch.Generator().manual_seed(0), 1.0, 0.0)
            with torch.enable_grad():
                event = online.update({"panorama": features})
            updates.append(event)
            print(
                json.dumps(
                    dict(
                        stream="training",
                        step=event["step"],
                        pre_update=event["counts"]["panorama"],
                        changes=event["changes"],
                    )
                ),
                flush=True,
            )
    results: list[dict] = []
    for bank in cubes.split(64):
        src.maps["photo"] = bank
        if "photo" not in src.test_cities:
            src.test_cities.append("photo")
        x = src.panorama("photo", gen, 1.0, 0.0)
        order = torch.randperm(64, generator=gen)
        logits = net({"panorama": x[:, :, order]})["panorama"]
        correct = count_unique(logits, order)
        # A candidate permutation alone must never change the verdict.
        plain = net({"panorama": x})["panorama"]
        if not torch.equal(correct, count_unique(plain, torch.arange(64))):
            raise ValueError("Panorama match depends on candidate order")
        results.append(dict(correct=int(correct.sum()), n=384, faces=correct.sum(1).tolist()))
    return dict(
        source=source,
        domain="ground photography, unmodified",
        projected=hashes,
        training_replay=updates,
        evaluated_digest=online.digest,
        original_banks=len(primary) // 64,
        additional_banks=(len(cubes) - len(primary)) // 64,
        plane=src.plane,
        threshold=0.9,
        banks=results,
        passed=all(b["correct"] / b["n"] >= 0.9 for b in results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "initial", "seam", "folder", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--additional", type=Path, help="New independent bank(s), after both original banks"
    )
    parser.add_argument(
        "--replay-training",
        type=Path,
        help="Adapt a disposable copy once per verified training bank before evaluation",
    )
    args = parser.parse_args()
    result = audit(
        args.root, args.initial, args.seam, args.folder, args.additional, args.replay_training
    )
    with args.out.open("x") as stream:
        json.dump(result, stream)
    print(result["banks"], result["passed"])
